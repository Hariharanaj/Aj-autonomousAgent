"""A model withdrawn by its host (HTTP 404) must fall back to the local model."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from aj_assistant.llm.base import LLMConfig, LLMError, Message
from aj_assistant.llm.openai_client import OpenAILLM
from aj_assistant.llm.resilient import ResilientLLM


def _llm(fallback):
    config = LLMConfig(provider="openrouter", model="gone:free")
    primary = OpenAILLM(config=config, base_url="https://openrouter.invalid/api", api_key="test")
    return ResilientLLM(primary=primary, fallback=fallback)


def _response(status):
    response = requests.Response()
    response.status_code = status
    response.raw = MagicMock()
    return response


def test_404_uses_the_local_model():
    fallback = MagicMock()
    fallback.chat.return_value = "local"
    fallback.stream.return_value = iter(["local"])
    with patch("requests.post", side_effect=lambda *a, **k: _response(404)):
        assert _llm(fallback).chat([Message("user", "hi")]) == "local"
        assert list(_llm(fallback).stream([Message("user", "hi")])) == ["local"]


def test_rejected_key_is_still_reported():
    fallback = MagicMock()
    with patch("requests.post", side_effect=lambda *a, **k: _response(401)):
        with pytest.raises(LLMError):
            _llm(fallback).chat([Message("user", "hi")])
    fallback.chat.assert_not_called()


@pytest.mark.parametrize("blank", ["", "  \n"])
def test_blank_reply_uses_the_local_model(blank):
    primary, fallback = MagicMock(), MagicMock()
    primary.chat.return_value = MagicMock(content=blank)
    primary.stream.return_value = iter([])
    fallback.chat.return_value = "local"
    fallback.stream.return_value = iter(["local"])
    llm = ResilientLLM(primary=primary, fallback=fallback)
    assert llm.chat([Message("user", "hi")]) == "local"
    assert list(llm.stream([Message("user", "hi")])) == ["local"]


def test_normal_reply_does_not_use_the_local_model():
    primary, fallback = MagicMock(), MagicMock()
    primary.stream.return_value = iter(["cloud"])
    llm = ResilientLLM(primary=primary, fallback=fallback)
    assert list(llm.stream([Message("user", "hi")])) == ["cloud"]
    fallback.stream.assert_not_called()
