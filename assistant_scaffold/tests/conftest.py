"""
conftest.py — Shared fixtures for GraphAgentLoop test suite.

All external dependencies (LLM, tools, filesystem) are mocked.
No real network calls, no real subprocess, no real disk access.
"""

import pytest
from unittest.mock import MagicMock, patch

from aj_assistant.agent.graph_loop import GraphAgentLoop
from aj_assistant.agent.models import ToolCall, VerificationResult


# ── LLM response factories ─────────────────────────────────────────────────────

def _llm_response(content: str):
    """Create a mock LLMResponse object."""
    resp = MagicMock()
    resp.content = content
    resp.model   = "mock-model"
    resp.input_tokens  = 10
    resp.output_tokens = 20
    return resp


def _done_response(summary: str = "Task complete"):
    return _llm_response(f"[DONE: {summary}]")


def _tool_response(name: str, command: str = None, path: str = None,
                   content: str = None, query: str = None) -> MagicMock:
    """Create a mock LLMResponse that contains an XML tool_call block."""
    parts = [f"<tool_call><name>{name}</name>"]
    if command: parts.append(f"<command>{command}</command>")
    if path:    parts.append(f"<path>{path}</path>")
    if content: parts.append(f"<content>{content}</content>")
    if query:   parts.append(f"<query>{query}</query>")
    parts.append("</tool_call>")
    return _llm_response("".join(parts))


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_llm():
    """A fully mocked LLM. Tests configure .chat.return_value as needed."""
    llm = MagicMock()
    llm.model = "mock-model"
    llm.chat.return_value = _done_response()
    return llm


@pytest.fixture
def mock_tools():
    """A fully mocked ToolRegistry. .run() returns '[mock output]' by default."""
    tools = MagicMock()
    tools.run.return_value = "[mock tool output]"
    tools.tool_names.return_value = [
        "bash", "file_read", "file_write", "file_edit",
        "list_dir", "grep", "web_search", "python_repl", "web_scrape",
    ]
    tools.start_mcp_server.return_value = "MCP server started"
    tools.mcp_clients = {}
    return tools


@pytest.fixture
def graph_loop(mock_llm, mock_tools):
    """
    Fully initialized GraphAgentLoop with all I/O mocked.
    This is the primary fixture for all agent tests.
    """
    return GraphAgentLoop(llm=mock_llm, tool_registry=mock_tools)


# ── Response helpers re-exported for test files ────────────────────────────────
@pytest.fixture
def make_done_response():
    return _done_response

@pytest.fixture
def make_tool_response():
    return _tool_response
