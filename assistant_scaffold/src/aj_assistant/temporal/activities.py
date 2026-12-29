"""
Temporal Activities — Phase 6: Distributed Execution

Activities are the "leaf nodes" of a Temporal workflow. They do the actual
heavy lifting: calling external APIs, running bash commands, querying the LLM.
Because they are Activities, Temporal automatically handles retries on failure.

MIGRATION NOTE: All references to the legacy AgentLoop (loop.py) have been
removed. This module now uses GraphAgentLoop exclusively.
"""

import asyncio
from typing import Any, Dict, List
from temporalio import activity

from aj_assistant.config import Settings
from aj_assistant.llm.router import ModelRouter
from aj_assistant.llm.base import Message
from aj_assistant.tools.registry import ToolRegistry

# Global singletons for the worker process
_settings = Settings()
_router   = ModelRouter(_settings)
_tools    = ToolRegistry()


@activity.defn
async def agent_reason_activity(payload: dict) -> dict:
    """
    Calls the LLM to decide the next action based on the conversation history.
    Parses the response for XML <tool_call> blocks.
    """
    mode     = payload.get("mode", "auto")
    raw_msgs = payload.get("messages", [])

    if mode == "auto" and raw_msgs:
        last_user = next((m["content"] for m in reversed(raw_msgs) if m["role"] == "user"), "")
        mode      = _router.detect_mode(last_user)

    llm      = _router.get_llm(mode=mode)
    messages = [Message(role=m["role"], content=m["content"]) for m in raw_msgs]

    # Add agent prompt for tool instructions
    from aj_assistant.prompts.agent_prompt import get_agent_prompt_with_context
    messages.insert(1, Message(role="system", content=get_agent_prompt_with_context(
        model=getattr(llm, "model", "default")
    )))

    # Blocking call: keep it off the worker's event loop
    response = await asyncio.to_thread(llm.chat, messages)

    # Parse tool calls using the canonical models module (no loop.py dependency)
    from aj_assistant.agent.models import parse_all_tool_calls
    calls = parse_all_tool_calls(response.content)

    return {
        "content": response.content,
        "tool_calls": [
            {
                "name": tc.name,
                "parameters": {
                    "command": tc.command,
                    "path":    tc.path,
                    "content": tc.content,
                    "query":   tc.query,
                    "old_str": tc.old_str,
                    "new_str": tc.new_str,
                    "kwargs":  tc.kwargs,
                }
            }
            for tc in calls
        ]
    }


@activity.defn
async def execute_tool_activity(payload: dict) -> dict:
    """
    Executes a specific tool via GraphAgentLoop's tool_node.
    Replaces the legacy AgentLoop.execute_tool() path.
    """
    from aj_assistant.agent.models import ToolCall
    from aj_assistant.agent.nodes.tool_node import tool_node

    name   = payload.get("name")
    params = payload.get("parameters", {})

    tool = ToolCall(
        name    = name,
        command = params.get("command"),
        path    = params.get("path"),
        content = params.get("content"),
        query   = params.get("query"),
        old_str = params.get("old_str"),
        new_str = params.get("new_str"),
        kwargs  = params.get("kwargs") or {},
    )

    # Build a minimal graph state and run the tool_node directly
    state = {
        "tool_call_obj":       tool,
        "tools":               _tools,
        "messages":            [],
        "verification_failures": [],
        "last_tool_result":    "",
    }

    try:
        result_state = await asyncio.to_thread(tool_node, state)
        return {"result": result_state.get("last_tool_result", ""), "error": None}
    except Exception as e:
        return {"result": None, "error": str(e)}


@activity.defn
async def build_context_activity(query: str) -> str:
    """
    Builds the full system prompt with RepoMap, Memory, and Knowledge Graph.
    This runs as an activity because it queries external DBs (Neo4j, Postgres).
    """
    from aj_assistant.prompts.fast_prompt import get_chat_prompt
    import os
    from aj_assistant.context.repo_map import RepoMap
    from aj_assistant.memory.manager import MemoryManager
    from aj_assistant.graph.knowledge_graph import KnowledgeGraph

    system_prompt = get_chat_prompt("auto")

    def _repo_section() -> str:
        _src_root = os.path.normpath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../")
        )
        repo = RepoMap(os.environ.get("AJ_PROJECT_ROOT", _src_root))
        return repo.format_for_prompt(query)

    async def _memory_section() -> str:
        async with await MemoryManager.create(session_id="temporal_worker") as mem:
            return await mem.build_context_block(query)

    def _kg_section() -> str:
        return KnowledgeGraph().format_for_prompt(query)

    # Each section is optional, so one failing must not drop the others.
    sections = await asyncio.gather(
        asyncio.to_thread(_repo_section),
        _memory_section(),
        asyncio.to_thread(_kg_section),
        return_exceptions=True,
    )
    for section in sections:
        if isinstance(section, BaseException):
            activity.logger.warning("Context section unavailable: %s", section)
        elif section:
            system_prompt += "\n" + section

    return system_prompt
