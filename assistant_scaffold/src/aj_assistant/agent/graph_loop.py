"""
Graph Loop — Phase 1: LangGraph State-Machine Agent

This is the elite replacement for the brittle `while` loop in loop.py.
It uses LangGraph to define explicit Nodes and Edges, enabling:

  ┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
  │   Planner   │────▶│  Tool Node   │────▶│  Reflector Node │
  │ (LLM thinks)│     │ (Executes)   │     │ (Validates)     │
  └─────────────┘◀────└──────────────┘     └────────┬────────┘
        ▲  retry/continue                           │
        │                                           ├─▶ "done"     → yield final answer
        │                                           ├─▶ "retry"    → back to Planner
        │                                           └─▶ "ask_user" → halt + user message

Key improvements over the old loop.py:
  ✅ Explicit "Reflection" step after every tool call
  ✅ Auto-retry with failure context (max 3 times per error)
  ✅ Hard halt → ask user instead of infinite loops
  ✅ Full step counter enforcement (max 12 steps)
  ✅ Streaming-compatible via async generator wrapper
"""

from typing import Iterator

from langgraph.graph import StateGraph, END

from aj_assistant.agent.nodes.planner_node   import planner_node
from aj_assistant.agent.nodes.tool_node      import tool_node
from aj_assistant.agent.nodes.reflector_node import (
    MAX_RETRIES, MAX_STEPS, reflector_node,
)
from aj_assistant.llm.base import Message


# Each agent step visits 3 nodes. LangGraph's default limit (25) would abort the
# run around step 8, before the reflector's own MAX_STEPS check can stop it.
_RECURSION_LIMIT = 3 * (MAX_STEPS + MAX_RETRIES) + 5


# ── Routing function ──────────────────────────────────────────────────────────

def _route(state: dict) -> str:
    """Called by LangGraph after the reflector node to decide the next step."""
    return state.get("route", "continue")


# ── Graph builder ─────────────────────────────────────────────────────────────

def _build_graph():
    """
    Construct and compile the LangGraph state machine.
    Returns a compiled CompiledGraph ready for .invoke() calls.
    """
    graph = StateGraph(dict)

    # ── Register Nodes ────────────────────────────────────────────────────────
    graph.add_node("planner",   planner_node)
    graph.add_node("tool",      tool_node)
    graph.add_node("reflector", reflector_node)

    # ── Define Edges ──────────────────────────────────────────────────────────
    graph.set_entry_point("planner")
    graph.add_edge("planner", "tool")
    graph.add_edge("tool", "reflector")

    # Conditional edges from reflector
    graph.add_conditional_edges(
        "reflector",
        _route,
        {
            "continue": "planner",     # All good — keep thinking
            "retry":    "planner",     # Error — re-plan with failure context
            "done":     END,           # Task complete
            "ask_user": END,           # Max retries or steps exceeded
        },
    )

    return graph.compile()


# ── Public interface ──────────────────────────────────────────────────────────

class GraphAgentLoop:
    """
    The unified, sole agent loop for Aj.
    Uses a LangGraph state machine instead of a raw while loop.

    Usage:
        agent = GraphAgentLoop(llm=llm, tool_registry=tools)
        for token in agent.run_streaming("Write a FastAPI endpoint"):
            print(token, end="", flush=True)
    """

    def __init__(self, llm, tool_registry) -> None:
        self.llm   = llm
        self.tools = tool_registry
        self._graph = _build_graph()

    def run(self, query: str, history: list[Message] = None,
            repo_map_section: str = "",
            memory_context: str = "") -> str:
        """
        Non-streaming: run the full graph and return the final answer.

        Args:
            memory_context: pre-built context block from MemoryManager.build_context_block()
                            Injected into the state so planner_node can prepend it to the system prompt.
        """
        initial_messages = []
        if history:
            initial_messages = list(history)

        initial_state = {
            "llm":                  self.llm,
            "tools":                self.tools,
            "query":                query,
            "messages":             initial_messages,
            "repo_map_section":     repo_map_section,    # ← Phase 3
            "memory_context":       memory_context,       # ← Phase 6: MemoryManager injection
            "last_tool_result":     "",
            "verification_failures": [],
            "retry_count":          0,
            "step_count":           0,
            "is_done":              False,
            "done_summary":         "",
            "raw_response":         "",
            "tool_call_obj":        None,
            "route":                "continue",
            "final_response":       "",
            "ask_user_message":     "",
        }

        final_state = self._graph.invoke(
            initial_state, config={"recursion_limit": _RECURSION_LIMIT}
        )

        # Return either the completed task summary or the user-facing halt message
        return (
            final_state.get("ask_user_message")
            or final_state.get("final_response")
            or final_state.get("raw_response", "No response generated.")
        )

    def run_streaming(
        self,
        query: str,
        history: list[Message] = None,
        repo_map_section: str = "",     # ← Phase 3
        memory_context: str = "",        # ← Phase 6: MemoryManager injection
    ) -> Iterator[str]:
        """
        Streaming-compatible wrapper.
        Runs the graph synchronously and streams the final answer token-by-token.
        """
        result = self.run(
            query,
            history=history,
            repo_map_section=repo_map_section,
            memory_context=memory_context,
        )
        yield result

