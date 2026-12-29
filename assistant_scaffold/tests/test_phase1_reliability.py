import asyncio
import urllib.error
from unittest.mock import MagicMock, patch

import pytest
import requests

from aj_assistant.agent.nlu_classifier import classify_intents
from aj_assistant.agent.orchestrator import _iterate_sync
from aj_assistant.api.limits import SlidingWindowRateLimiter
from aj_assistant.voice.pipeline import _query_backend
from aj_assistant.llm.base import (
    BaseLLM,
    LLMConfig,
    LLMResponse,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from aj_assistant.llm.ollama import OllamaLLM
from aj_assistant.llm.openai_client import OpenAILLM
from aj_assistant.llm.resilient import ResilientLLM
from aj_assistant.llm.base import Message


def _config(provider: str = "openrouter") -> LLMConfig:
    return LLMConfig(
        provider=provider,
        model="test-model",
        timeout_seconds=1,
    )


def test_openrouter_http_errors_are_typed_and_not_fake_responses() -> None:
    client = OpenAILLM(_config(), "https://openrouter.ai/api", "test-key")
    response = MagicMock(status_code=429)
    response.raise_for_status.side_effect = requests.HTTPError(response=response)

    with patch("aj_assistant.llm.openai_client.requests.post", return_value=response):
        with pytest.raises(LLMResponseError) as raised:
            client.chat([Message(role="user", content="hello")])

    assert raised.value.retryable is True
    assert raised.value.provider == "openrouter"
    assert "API Error" not in str(raised.value)


def test_ollama_connection_errors_are_typed() -> None:
    client = OllamaLLM(_config("ollama"), "http://localhost:11434")

    with patch(
        "aj_assistant.llm.ollama.urllib.request.urlopen",
        side_effect=urllib.error.URLError("connection refused"),
    ):
        with pytest.raises(LLMUnavailableError) as raised:
            client.chat([Message(role="user", content="hello")])

    assert raised.value.provider == "ollama"
    assert raised.value.retryable is True


def test_sync_stream_bridge_does_not_change_values() -> None:
    async def collect() -> list[str]:
        values = []
        async for value in _iterate_sync(lambda: iter(["a", "b", "c"])):
            values.append(value)
        return values

    assert asyncio.run(collect()) == ["a", "b", "c"]


def test_nlu_provider_failure_always_returns_a_list() -> None:
    failing_llm = MagicMock()
    failing_llm.chat.side_effect = RuntimeError("provider down")

    result = classify_intents("hello", failing_llm)

    assert isinstance(result, list)
    assert result[0]["action"] == "none"


def test_unambiguous_intent_skips_classifier_model_call() -> None:
    llm = MagicMock()
    result = classify_intents("what time is it", llm)

    assert result[0]["action"] == "get_datetime"
    llm.chat.assert_not_called()


def test_unknown_model_action_is_safe_chat_intent() -> None:
    llm = MagicMock()
    llm.chat.return_value = LLMResponse(
        content='[{"action":"run_anything","params":{"command":"rm -rf /"}}]',
        model="test",
    )

    result = classify_intents("do something", llm)

    assert result[0]["action"] == "none"
    assert result[0]["params"] == {}
    assert result[0]["is_agentic"] is False


def test_rate_limiter_rejects_only_after_limit() -> None:
    limiter = SlidingWindowRateLimiter()
    assert limiter.check("local", 2, 60) == (True, 0)
    assert limiter.check("local", 2, 60) == (True, 0)
    allowed, retry_after = limiter.check("local", 2, 60)
    assert allowed is False
    assert retry_after >= 1


def test_voice_backend_collects_only_message_events() -> None:
    response = MagicMock()
    response.iter_lines.return_value = [
        "event: thread_id", "data: thread-1", "",
        "event: message", "data: hello ", "data: AJ", "",
        "event: dream_warning", "data: ignore this", "",
        "event: done", "data: [DONE]",
    ]
    with patch("aj_assistant.voice.pipeline.requests.post", return_value=response) as post:
        assert _query_backend("hello") == "hello AJ"

    payload = post.call_args.kwargs["json"]
    assert payload["query"] == "hello"
    assert payload["voice_mode"] is True


class _FailingPrimary(BaseLLM):
    def chat(self, messages):
        raise LLMTimeoutError("primary timed out", provider="openrouter")

    def stream(self, messages):
        raise LLMUnavailableError("primary unavailable", provider="openrouter")
        yield "never"


class _WorkingFallback(BaseLLM):
    def chat(self, messages):
        return LLMResponse(content="local answer", model="llama3.1:8b")

    def stream(self, messages):
        yield "local"


def test_resilient_llm_fails_over_only_on_retryable_errors() -> None:
    primary = _FailingPrimary(_config())
    fallback = _WorkingFallback(_config("ollama"))
    llm = ResilientLLM(primary, fallback)

    assert llm.chat([]).content == "local answer"
    assert list(llm.stream([])) == ["local"]
