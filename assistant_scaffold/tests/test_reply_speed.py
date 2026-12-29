"""Hidden reasoning is skipped where it only costs time, and kept for the agent."""

import pytest

from aj_assistant.agent.orchestrator import AgentOrchestrator
from aj_assistant.config import Settings
from aj_assistant.llm.base import Message
from aj_assistant.llm.router import ModelRouter

OFF = {"enabled": False}


@pytest.fixture
def orchestrator():
    instance = AgentOrchestrator.__new__(AgentOrchestrator)     # no stores or tools needed
    instance._router = ModelRouter(Settings(openrouter_api_key="test"))
    return instance


def _reasoning(llm):
    payload = llm.primary._prepare_payload([Message("user", "hi")])
    return payload.get("reasoning")


def test_classifier_and_quick_chat_skip_reasoning(orchestrator):
    classifier = orchestrator._get_classifier_llm()
    assert _reasoning(classifier) == OFF
    assert "lightning" in classifier.config.model
    assert _reasoning(orchestrator._get_chat_llm("auto", "hello")) == OFF


def test_agent_and_deep_chat_keep_reasoning(orchestrator):
    assert _reasoning(orchestrator._get_llm("auto", "hello")[0]) is None
    assert _reasoning(orchestrator._get_chat_llm("coding", "hello", deep=True)) is None


def test_chat_and_agent_pick_the_same_model(orchestrator):
    for mode, deep in (("auto", False), ("coding", False), ("auto", True)):
        agent, _ = orchestrator._get_llm(mode, "hello", deep=deep)
        assert orchestrator._get_chat_llm(mode, "hello", deep=deep).config.model == agent.config.model
