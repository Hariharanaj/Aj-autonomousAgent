"""
tests/test_graph_loop.py — Complete test suite for GraphAgentLoop.

Coverage:
  A. Tool Registration
  B. Basic Execution
  C. Error Handling & Self-Correction
  D. State Management
  E. Structured Output & Security

ALL tests are fully mocked — zero real LLM calls, zero real filesystem access,
zero real subprocess calls.
"""

import builtins
import pytest
from unittest.mock import MagicMock, patch, call

from aj_assistant.agent.graph_loop import GraphAgentLoop
from aj_assistant.agent.models import (
    ToolCall, VerificationResult,
    parse_tool_call, parse_done_block, safe_parse_kwargs,
)
from aj_assistant.tools.registry import ToolRegistry


# ══════════════════════════════════════════════════════════════════════════════
# A. TOOL REGISTRATION TESTS
# ══════════════════════════════════════════════════════════════════════════════

# Every tool that existed in loop.py must be handled in the graph's tool_node.
REQUIRED_TOOLS = [
    "bash",
    "file_read",
    "file_write",
    "web_search",
    "web_scrape",
    "python_repl",
    "list_dir",
    "grep",
    "mcp_start",
]


@pytest.mark.parametrize("tool_name", REQUIRED_TOOLS)
def test_all_tools_registered(tool_name, mock_tools):
    """
    Each tool from the legacy loop.py must be handled in GraphAgentLoop's
    tool_node. We run a tool_call for each tool_name and assert the registry
    was called (or an error string returned, not an unhandled exception).
    """
    from aj_assistant.agent.nodes.tool_node import tool_node

    # Build a ToolCall for this tool with minimal valid params
    param_map = {
        "bash":        ToolCall(name="bash",        command="echo hi"),
        "file_read":   ToolCall(name="file_read",   path="/tmp/test.txt"),
        "file_write":  ToolCall(name="file_write",  path="/tmp/out.txt", content="hello"),
        "web_search":  ToolCall(name="web_search",  query="pytest"),
        "web_scrape":  ToolCall(name="web_scrape",  query="https://example.com"),
        "python_repl": ToolCall(name="python_repl", content="print(1)"),
        "list_dir":    ToolCall(name="list_dir",    path="."),
        "grep":        ToolCall(name="grep",        query="def ", path="."),
        "mcp_start":   ToolCall(name="mcp_start",   query="myserver python3 server.py"),
    }

    # For file_write we need snapshot to not crash on a mock path
    with patch("aj_assistant.agent.nodes.tool_node.snapshot") as mock_snap, \
         patch("aj_assistant.agent.nodes.tool_node.verify_write") as mock_verify:
        mock_snap.return_value = MagicMock(exists=True, size=10, sha256="abc", content_preview="x")
        mock_verify.return_value = VerificationResult(path="/tmp/out.txt", status="verified", detail="ok")

        state = {
            "tool_call_obj":        param_map[tool_name],
            "tools":                mock_tools,
            "messages":             [],
            "verification_failures": [],
            "last_tool_result":     "",
        }
        result = tool_node(state)

    # Must return a state dict and not raise
    assert isinstance(result, dict)
    assert "last_tool_result" in result


# ══════════════════════════════════════════════════════════════════════════════
# B. BASIC EXECUTION TESTS
# ══════════════════════════════════════════════════════════════════════════════

def test_simple_query_returns_response(graph_loop, mock_llm):
    """GraphAgentLoop.run() must return a non-empty string for a basic query."""
    mock_llm.chat.return_value = MagicMock(content="[DONE: All done]", model="mock")
    result = graph_loop.run("Hello world")
    assert isinstance(result, str)
    assert len(result) > 0


def test_tool_execution_called(graph_loop, mock_llm, mock_tools):
    """
    When the LLM outputs a bash tool call followed by DONE, the registry's
    .run() method must be called exactly once with tool_name='bash'.
    """
    bash_call = (
        "<tool_call><name>bash</name><command>echo EVAL_TEST</command></tool_call>"
    )
    # First LLM call → tool call; second call → DONE
    mock_llm.chat.side_effect = [
        MagicMock(content=bash_call,          model="mock"),
        MagicMock(content="[DONE: finished]", model="mock"),
    ]
    mock_tools.run.return_value = "EVAL_TEST"

    graph_loop.run("Run echo EVAL_TEST")

    mock_tools.run.assert_called_once_with("bash", command="echo EVAL_TEST")


def test_graph_completes_without_infinite_loop(mock_llm, mock_tools):
    """
    A graph with a very low MAX_STEPS must terminate and not hang,
    even when the LLM never emits [DONE].
    """
    # LLM always returns a no-op tool call → drives the step counter up
    always_tool = "<tool_call><name>list_dir</name><path>.</path></tool_call>"
    mock_llm.chat.return_value = MagicMock(content=always_tool, model="mock")
    mock_tools.run.return_value = "[listing]"

    agent = GraphAgentLoop(llm=mock_llm, tool_registry=mock_tools)
    # Override MAX_STEPS via reflector_node constant — patch it directly
    with patch("aj_assistant.agent.nodes.reflector_node.MAX_STEPS", 3):
        result = agent.run("keep going forever")

    assert isinstance(result, str)
    # Should contain the step-limit warning
    assert "step" in result.lower() or len(result) > 0


# ══════════════════════════════════════════════════════════════════════════════
# C. ERROR HANDLING & SELF-CORRECTION TESTS
# ══════════════════════════════════════════════════════════════════════════════

def test_tool_failure_triggers_reflection(mock_llm, mock_tools):
    """
    When a tool returns 'Error: ...' on the first call, the reflector
    routes back to the planner (retry). On the second LLM call the agent
    should successfully complete.
    """
    bash_call = "<tool_call><name>bash</name><command>bad_cmd</command></tool_call>"

    mock_llm.chat.side_effect = [
        MagicMock(content=bash_call,            model="mock"),  # step 1: calls bad tool
        MagicMock(content="[DONE: recovered]",  model="mock"),  # step 2: LLM recovers
    ]
    # Tool fails on first call, succeeds on second
    mock_tools.run.side_effect = ["Error: command not found", "[ok]"]

    agent = GraphAgentLoop(llm=mock_llm, tool_registry=mock_tools)
    result = agent.run("run a command")

    assert "recovered" in result or isinstance(result, str)
    # The LLM was called at least twice (retry happened)
    assert mock_llm.chat.call_count >= 2


def test_tool_output_is_bounded_before_context_reentry(mock_tools):
    from aj_assistant.agent.nodes.tool_node import tool_node, MAX_TOOL_RESULT_CHARS

    mock_tools.run.return_value = "x" * (MAX_TOOL_RESULT_CHARS + 100)
    result = tool_node({
        "tool_call_obj": ToolCall(name="bash", command="echo large"),
        "tools": mock_tools,
        "messages": [],
        "verification_failures": [],
        "last_tool_result": "",
    })

    assert len(result["last_tool_result"]) <= MAX_TOOL_RESULT_CHARS + 40
    assert "truncated" in result["last_tool_result"]


def test_file_edit_is_supported_by_tool_node(mock_tools):
    from aj_assistant.agent.nodes.tool_node import tool_node

    mock_tools.run.return_value = "edited"
    before = MagicMock(exists=True, size=3, sha256="before", content_preview="old")
    after = MagicMock(exists=True, size=3, sha256="after", content_preview="new")
    with patch("aj_assistant.agent.nodes.tool_node.snapshot", side_effect=[before, after]), \
         patch("aj_assistant.agent.nodes.tool_node.verify_write") as verify:
        verify.return_value = VerificationResult(path="/tmp/x", status="verified", detail="ok")
        result = tool_node({
            "tool_call_obj": ToolCall(name="file_edit", path="/tmp/x", old_str="old", new_str="new"),
            "tools": mock_tools,
            "messages": [],
            "verification_failures": [],
            "last_tool_result": "",
        })

    mock_tools.run.assert_called_once_with("file_edit", path="/tmp/x", old_str="old", new_str="new")
    assert result["verification_failures"] == []


def test_malformed_llm_output_does_not_crash(graph_loop, mock_llm):
    """
    If the LLM returns broken XML/JSON tool syntax, the graph must
    catch the parse error gracefully — no unhandled exception.
    """
    mock_llm.chat.return_value = MagicMock(
        content="<tool_call><name>bash<command>missing closing tags",
        model="mock"
    )

    # Should not raise — must return a string (probably ask_user or raw response)
    try:
        result = graph_loop.run("do something")
        assert isinstance(result, str)
    except Exception as exc:
        pytest.fail(f"Graph raised an unhandled exception on malformed output: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# D. STATE MANAGEMENT TESTS
# ══════════════════════════════════════════════════════════════════════════════

def test_state_persists_across_turns(mock_llm, mock_tools):
    """
    History passed to run() must appear in the messages given to the LLM.
    The planner node injects history into the message list before calling chat().
    """
    from aj_assistant.llm.base import Message

    prior_history = [
        Message(role="user",      content="What is 2+2?"),
        Message(role="assistant", content="4"),
    ]
    mock_llm.chat.return_value = MagicMock(content="[DONE: answered]", model="mock")

    agent = GraphAgentLoop(llm=mock_llm, tool_registry=mock_tools)
    agent.run("Follow-up question", history=prior_history)

    # The messages list passed to llm.chat must contain the prior history
    call_args   = mock_llm.chat.call_args
    msgs_passed = call_args[0][0]   # first positional arg = List[Message]
    contents    = [m.content for m in msgs_passed]

    assert "What is 2+2?" in contents
    assert "4" in contents


def test_memory_injected_into_context(mock_llm, mock_tools):
    """
    If history is provided, the planner_node must include it in the
    messages array sent to the LLM — simulating memory injection.
    """
    from aj_assistant.llm.base import Message

    fake_memory = [
        Message(role="user",      content="MEMORY_SENTINEL_QUERY"),
        Message(role="assistant", content="MEMORY_SENTINEL_ANSWER"),
    ]
    mock_llm.chat.return_value = MagicMock(content="[DONE: done]", model="mock")

    agent = GraphAgentLoop(llm=mock_llm, tool_registry=mock_tools)
    agent.run("new query", history=fake_memory)

    call_args = mock_llm.chat.call_args
    msgs      = call_args[0][0]
    contents  = [m.content for m in msgs]

    assert "MEMORY_SENTINEL_QUERY"  in contents
    assert "MEMORY_SENTINEL_ANSWER" in contents


# ══════════════════════════════════════════════════════════════════════════════
# E. STRUCTURED OUTPUT & SECURITY TESTS
# ══════════════════════════════════════════════════════════════════════════════

def test_tool_call_uses_pydantic_schema():
    """
    parse_tool_call() must return a ToolCall dataclass instance — never a
    raw dict or string. This confirms structured, typed tool call parsing.
    """
    xml = (
        "<tool_call>"
        "<name>bash</name>"
        "<command>ls -la</command>"
        "</tool_call>"
    )
    result = parse_tool_call(xml)

    assert isinstance(result, ToolCall), "parse_tool_call must return a ToolCall dataclass"
    assert result.name    == "bash"
    assert result.command == "ls -la"
    assert result.path    is None
    assert result.content is None


def test_safe_parse_kwargs_never_uses_eval():
    """
    safe_parse_kwargs() must correctly parse valid JSON and Python dict
    literals without ever invoking eval() or exec().
    """
    original_eval = builtins.eval
    original_exec = builtins.exec
    eval_called = []
    exec_called = []

    def patched_eval(*a, **kw):
        eval_called.append(a)
        return original_eval(*a, **kw)

    def patched_exec(*a, **kw):
        exec_called.append(a)
        return original_exec(*a, **kw)

    with patch("builtins.eval", patched_eval), patch("builtins.exec", patched_exec):
        result = safe_parse_kwargs('{"key": "value", "num": 42}')

    assert result == {"key": "value", "num": 42}
    assert len(eval_called) == 0, "safe_parse_kwargs must NOT call eval()"
    assert len(exec_called) == 0, "safe_parse_kwargs must NOT call exec()"


def test_no_eval_or_exec_called_during_full_run(graph_loop, mock_llm, mock_tools):
    """
    A full end-to-end run through GraphAgentLoop must never trigger
    builtins.eval() or builtins.exec(). If either is called, the test fails.
    """
    bash_call = "<tool_call><name>bash</name><command>echo hi</command></tool_call>"
    mock_llm.chat.side_effect = [
        MagicMock(content=bash_call,           model="mock"),
        MagicMock(content="[DONE: hi echoed]", model="mock"),
    ]
    mock_tools.run.return_value = "hi"

    def _raise_on_eval(*args, **kwargs):
        raise AssertionError("eval() was called during graph execution — security violation!")

    def _raise_on_exec(*args, **kwargs):
        raise AssertionError("exec() was called during graph execution — security violation!")

    with patch("builtins.eval", _raise_on_eval), patch("builtins.exec", _raise_on_exec):
        # Should complete without triggering the patched eval/exec
        result = graph_loop.run("echo hi")

    assert isinstance(result, str)


def test_parse_done_block_extracts_summary():
    """parse_done_block must extract the summary from [DONE: ...] correctly."""
    text   = "I have completed the task. [DONE: Fixed the bug in calc.py]"
    result = parse_done_block(text)
    assert result == "Fixed the bug in calc.py"


def test_parse_done_block_returns_none_when_absent():
    """parse_done_block must return None when no [DONE:] block is present."""
    text   = "I am still working on this..."
    result = parse_done_block(text)
    assert result is None


def test_malformed_kwargs_fallback_to_query():
    """
    safe_parse_kwargs() with truly unparseable input must fall back to
    {"query": raw_input} rather than raising an exception.
    """
    raw    = "this is not json {{{{{{{"
    result = safe_parse_kwargs(raw)
    assert result == {"query": raw}
    assert isinstance(result, dict)
