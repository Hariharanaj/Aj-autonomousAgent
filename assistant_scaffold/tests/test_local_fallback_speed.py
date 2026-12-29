"""The local model reads slowly, so it only gets the context a question needs."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aj_assistant.agent import orchestrator as module
from aj_assistant.agent.orchestrator import AgentOrchestrator
from aj_assistant.llm.base import LLMConfig, LLMUnavailableError, Message
from aj_assistant.llm.ollama import OllamaLLM
from aj_assistant.llm.resilient import ResilientLLM


@pytest.mark.parametrize("query", [
    "how does this project work", "where is MemoryManager defined", "what does server.py do",
    "explain build_context_block", "Which files import the router?", "how does AJ store memory",
])
def test_project_questions(query):
    assert module._is_project_question(query)


@pytest.mark.parametrize("query", [
    "In one short sentence, what is a hash map?", "why is the sky blue",
    "write a function to reverse a string", "which is better, React or Vue",
])
def test_general_questions(query):
    assert not module._is_project_question(query)


def _prompts_seen(query, cloud_up):
    """Run one real chat turn; return the system prompt the answering model got."""
    primary, fallback = MagicMock(), MagicMock()
    primary.stream.side_effect = (
        (lambda m: iter(["cloud"])) if cloud_up
        else LLMUnavailableError("down", provider="test")
    )
    fallback.stream.side_effect = lambda m: iter(["local"])
    llm = ResilientLLM(primary=primary, fallback=fallback)

    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch.use_full_prompt = False
    orch._router = MagicMock(**{"detect_mode.return_value": "coding",
                                "should_use_deep.return_value": False,
                                "get_llm.return_value": llm})
    orch._repo_map = MagicMock(**{"format_for_prompt.return_value": "<REPO>"})
    orch._kg = MagicMock(**{"format_for_prompt.return_value": "<KG>"})
    orch._memory = AsyncMock(**{
        "get_pending_action.return_value": None, "get_history.return_value": [],
        "build_context_block.return_value": "<MEMORY>",
        "build_document_context_block.return_value": "<DOCS>",
    })

    async def run():
        return [t async for t in orch.stream_handle({"query": query, "deep": False})]

    with patch.object(module, "classify_intents", return_value=[{"action": "none"}]):
        asyncio.run(run())
    return (primary if cloud_up else fallback).stream.call_args.args[0][0].content


def test_local_model_skips_project_context_for_general_questions():
    prompt = _prompts_seen("why is the sky blue", cloud_up=False)
    assert "<REPO>" not in prompt and "<KG>" not in prompt
    assert "<MEMORY>" in prompt and "<DOCS>" in prompt


def test_local_model_keeps_project_context_when_asked_about_the_project():
    prompt = _prompts_seen("how does this project work", cloud_up=False)
    assert all(s in prompt for s in ("<REPO>", "<KG>", "<MEMORY>", "<DOCS>"))


def test_cloud_model_still_gets_everything():
    prompt = _prompts_seen("why is the sky blue", cloud_up=True)
    assert all(s in prompt for s in ("<REPO>", "<KG>", "<MEMORY>", "<DOCS>"))


def test_local_model_stays_loaded_between_messages():
    payload = OllamaLLM(LLMConfig(provider="ollama", model="m"))._build_payload([Message("user", "hi")])
    assert payload["keep_alive"] == "20m"
