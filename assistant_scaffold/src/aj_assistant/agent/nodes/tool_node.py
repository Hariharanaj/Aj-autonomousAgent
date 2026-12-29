"""
Tool Node — Phase 1: LangGraph State-Machine

Executes the tool call decided by the Planner node.
Handles verification for file_write operations (Capybara Protocol)
and returns the output + any verification failures.
"""

from aj_assistant.agent.models import (
    ToolCall,
    snapshot,
    verify_write,
    VerificationResult,
    safe_parse_kwargs,
)
from aj_assistant.llm.base import Message


MAX_TOOL_RESULT_CHARS = 12_000


def _safe_run(tools, name: str, **kwargs) -> str:
    """Turn tool exceptions into retryable agent observations."""
    try:
        return str(tools.run(name, **kwargs))
    except Exception as exc:
        return f"Error: tool '{name}' failed safely: {exc}"


def _bounded_result(value: object) -> str:
    text = str(value)
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    omitted = len(text) - MAX_TOOL_RESULT_CHARS
    return text[:MAX_TOOL_RESULT_CHARS] + f"\n[… truncated {omitted:,} chars …]"


def tool_node(state: dict) -> dict:
    """
    LangGraph Node: Tool Executor
    ─────────────────────────────────────────────────────────
    Input state keys:  tool_call_obj, tools, messages
    Output state keys: last_tool_result, verification_failures, messages
    """
    tool_call: ToolCall = state.get("tool_call_obj")
    tools               = state["tools"]

    if not tool_call:
        # No tool call — nothing to execute, pass through
        return {**state, "last_tool_result": "", "verification_failures": []}

    name = tool_call.name
    verification_failures: list[VerificationResult] = []

    # ── Execute the tool ─────────────────────────────────────────────────────

    if name == "bash":
        if not tool_call.command:
            output = "Error: bash tool requires a <command>."
        else:
            output = _safe_run(tools, "bash", command=tool_call.command)

    elif name == "file_read":
        if not tool_call.path:
            output = "Error: file_read requires a <path>."
        else:
            output = _safe_run(tools, "file_read", path=tool_call.path)

    elif name == "file_write":
        if not tool_call.path or tool_call.content is None:
            output = "Error: file_write requires <path> and <content>."
        else:
            # Capybara SWD: snapshot before and after
            before = snapshot(tool_call.path)
            output = _safe_run(tools, "file_write", path=tool_call.path, content=tool_call.content)
            after  = snapshot(tool_call.path)
            result = verify_write(before, after, tool_call.path)
            output += f"\n[SWD] {result.detail}"
            if result.status != "verified":
                verification_failures.append(result)

    elif name == "file_edit":
        if not tool_call.path or tool_call.old_str is None or tool_call.new_str is None:
            output = "Error: file_edit requires <path>, <old_str>, and <new_str>."
        else:
            before = snapshot(tool_call.path)
            output = _safe_run(
                tools,
                "file_edit",
                path=tool_call.path,
                old_str=tool_call.old_str,
                new_str=tool_call.new_str,
            )
            after = snapshot(tool_call.path)
            result = verify_write(before, after, tool_call.path)
            output += f"\n[SWD] {result.detail}"
            if result.status not in {"verified", "unchanged"}:
                verification_failures.append(result)

    elif name == "web_search":
        if not tool_call.query:
            output = "Error: web_search requires a <query>."
        else:
            output = _safe_run(tools, "web_search", query=tool_call.query)

    elif name == "web_scrape":
        if not tool_call.query:
            output = "Error: web_scrape requires a <query> tag containing the URL."
        else:
            output = _safe_run(tools, "web_scrape", url=tool_call.query)

    elif name == "python_repl":
        if not tool_call.content:
            output = "Error: python_repl requires a <content> block."
        else:
            output = _safe_run(tools, "python_repl", code=tool_call.content)

    elif name == "list_dir":
        output = _safe_run(tools, "list_dir", path=tool_call.path or ".")

    elif name == "grep":
        if not tool_call.query:
            output = "Error: grep requires a <query>."
        else:
            output = _safe_run(tools, "grep", pattern=tool_call.query, path=tool_call.path or ".")

    elif name == "mcp_start":
        if not tool_call.query:
            output = "Error: mcp_start requires a <query> with 'server_name command...'."
        else:
            import shlex
            parts = tool_call.query.split(" ", 1)
            if len(parts) < 2:
                output = "Error: mcp_start format must be 'server_name command arg1...'."
            else:
                output = tools.start_mcp_server(parts[0], shlex.split(parts[1]))

    elif name.startswith("mcp__"):
        kwargs = tool_call.kwargs or (safe_parse_kwargs(tool_call.query) if tool_call.query else {})
        output = _safe_run(tools, name, **kwargs)

    else:
        output = f"Error: Unknown tool '{name}'."

    output = _bounded_result(output)

    return {
        **state,
        "last_tool_result":    output,
        "verification_failures": verification_failures,
    }
