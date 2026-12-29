"""
Planner Node — Phase 1: LangGraph State-Machine

Responsible for generating the next LLM reasoning step.
It reads the current AgentState (query, history, tool results),
calls the LLM, and returns the raw response + any parsed tool calls.
"""

import re
from typing import Optional

from aj_assistant.agent.models import parse_tool_call, parse_done_block, parse_think_block
from aj_assistant.llm.base import Message
from aj_assistant.prompts.agent_prompt import get_agent_prompt_with_context


def planner_node(state: dict) -> dict:
    """
    LangGraph Node: Planner
    ─────────────────────────────────────────────────────────
    Input state keys:  query, messages, retry_count, tool_results,
                       repo_map_section (Phase 3)
    Output state keys: messages (appended), raw_response, tool_call_name
    """
    llm              = state["llm"]
    messages         = state["messages"]
    query            = state["query"]
    repo_map_section = state.get("repo_map_section", "")   # ← Phase 3
    memory_context   = state.get("memory_context", "")     # ← Phase 6: MemoryManager

    # First step: system prompt + prior history + the task itself. This keys off
    # step_count, not "messages is empty", because history is passed in messages.
    if state.get("step_count", 0) == 0:
        system_prompt = get_agent_prompt_with_context(
            model=getattr(llm, "model", "qwen2.5-coder"),
            repo_map_section=repo_map_section,             # ← Phase 3
        )
        # Inject memory context into system prompt (from MemoryManager)
        if memory_context:
            system_prompt = system_prompt + "\n" + memory_context
        messages = [
            Message(role="system", content=system_prompt),
            *messages,
            Message(role="user",   content=query),
        ]
    else:
        # Every later step follows a tool call, so the LLM must see its output —
        # on success as well as on failure.
        last_tool_result = state.get("last_tool_result", "") or "(no output)"
        messages.append(Message(
            role="user",
            content=(
                f"[Tool output]\n{last_tool_result}\n\n"
                "Continue reasoning. Call the next tool if needed, "
                "or emit [DONE: one-line summary] if the task is complete."
            )
        ))

    # Call LLM (non-streaming for graph node)
    response = llm.chat(messages)
    raw      = response.content
    messages.append(Message(role="assistant", content=raw))

    # Parse what the LLM decided to do
    tool_call = parse_tool_call(raw)
    done      = parse_done_block(raw)

    # ── Parse-Failure Recovery ────────────────────────────────────────────────
    # If the model gave a conversational reply with no tool call and no [DONE],
    # inject a format-correction message so the agent doesn't silently stall.
    if not tool_call and not done and state.get("retry_count", 0) > 0:
        messages.append(Message(
            role="user",
            content=(
                "⚠️ FORMAT REMINDER: You must either:\n"
                "  1. Call a tool using <tool_call><name>tool_name</name>...</tool_call>\n"
                "  2. Signal completion using [DONE: your summary here]\n\n"
                "Do not give a conversational reply. Respond with one of the above formats now."
            )
        ))

    return {
        **state,
        "messages":      messages,
        "raw_response":  raw,
        "tool_call_obj": tool_call,       # ToolCall dataclass or None
        "is_done":       done is not None,
        "done_summary":  done or "",
    }
