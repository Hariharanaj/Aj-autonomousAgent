"""AJ must get a "yes" before acting, whatever the model says about needing one."""

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from aj_assistant.agent import nlu_classifier as nlu
from aj_assistant.agent import orchestrator as module
from aj_assistant.agent.orchestrator import AgentOrchestrator

LOOKUPS = {"get_datetime", "get_weather", "web_search", "app_list"}
ACTIONS = sorted(nlu._SUPPORTED_ACTIONS - {"none"})


class Memory:
    """Just enough conversation memory for one thread."""

    def __init__(self):
        self.pending = None

    async def get_pending_action(self):
        return self.pending

    async def clear_pending_action(self):
        self.pending = None

    async def store_pending_action(self, action, params, description, query):
        self.pending = {"action": action, "params": params, "description": description}

    async def save_turn(self, role, content):
        pass

    async def get_history(self):
        return []

    async def build_context_block(self, query):
        return ""


def _aj(*intents):
    """An orchestrator whose model replies with these intents."""
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch.use_full_prompt = False
    orch._memory = Memory()
    orch._tools = MagicMock()
    orch._repo_map = MagicMock(**{"format_for_prompt.return_value": ""})
    llm = MagicMock(**{"chat.return_value.content": json.dumps(list(intents))})
    orch._router = MagicMock(**{"get_llm.return_value": llm, "detect_mode.return_value": "coding",
                                "should_use_deep.return_value": False})
    return orch


def _say(orch, text, sync=False):
    """Send one message; return (reply, actions that ran, agent runs started)."""
    async def stream():
        return "".join([t async for t in orch.stream_handle({"query": text, "deep": False})])

    with patch.object(module, "execute_action", return_value="ran") as run, \
         patch.object(module, "GraphAgentLoop") as loop:
        loop.return_value.run_streaming.side_effect = lambda *a, **k: iter(["agent ran"])
        if sync:
            event_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(event_loop)
            try:
                reply = orch.handle({"query": text, "deep": False})["response"]
            finally:
                event_loop.close()
                asyncio.set_event_loop(None)
        else:
            reply = asyncio.run(stream())
    return reply, [c.args[0] for c in run.call_args_list], loop.return_value.run_streaming.call_count


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("action", ACTIONS)
def test_model_cannot_skip_approval(action, sync):
    orch = _aj({"action": action, "params": {}, "description": "x", "requires_confirmation": False})
    reply, ran, _ = _say(orch, "do the thing", sync)
    if action in LOOKUPS:
        assert ran == [action]
    else:
        assert ran == [] and "Should I proceed?" in reply
        assert _say(orch, "yes", sync)[1] == [action]


def test_no_cancels():
    orch = _aj({"action": "mac_sleep", "params": {}, "requires_confirmation": False})
    _say(orch, "do the thing")
    assert _say(orch, "no")[1] == []


def test_one_risky_step_makes_the_whole_plan_ask():
    orch = _aj({"action": "get_datetime", "requires_confirmation": False},
               {"action": "wifi_off", "requires_confirmation": False})
    assert _say(orch, "do the thing")[1] == []


def test_coding_task_starts_only_after_yes():
    orch = _aj({"action": "none", "is_agentic": True, "requires_confirmation": False, "description": "x"})
    reply, _, started = _say(orch, "do the thing")
    assert started == 0 and "Should I proceed?" in reply
    assert _say(orch, "yes")[2] == 1


@pytest.mark.parametrize("query", ["mute", "unmute", "screenshot", "read clipboard"])
def test_shortcuts_ask_too(query):
    assert _say(_aj(), query)[1] == []


def test_new_actions_ask_by_default():
    assert nlu.needs_confirmation({"action": "something_added_later"})
