"""The UI's microphone button: recording in, text out, nothing executed."""

import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from aj_assistant.api import server

URL = "/api/voice/transcribe"


@pytest.fixture
def client():
    return TestClient(server.app, base_url="http://127.0.0.1:8010")


def _whisper(monkeypatch, transcribe):
    class WhisperModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            return transcribe(audio), None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=WhisperModel))


def _send(client, data=b"recording", **kwargs):
    return client.post(URL, files={"audio": ("recording", data, "audio/webm")}, **kwargs)


def test_returns_what_was_said(client, monkeypatch):
    heard = []

    def transcribe(audio):
        heard.append(audio.read())
        return [SimpleNamespace(text=" Set volume"), SimpleNamespace(text=" to 40. ")]

    _whisper(monkeypatch, transcribe)
    response = _send(client, headers={"Origin": "http://localhost:3000"})
    assert response.json() == {"text": "Set volume to 40."}
    assert heard == [b"recording"]


def test_silence_is_empty_text(client, monkeypatch):
    _whisper(monkeypatch, lambda audio: [])
    assert _send(client).json() == {"text": ""}


def test_recording_without_any_audio_is_empty_text(client, monkeypatch):
    def no_frames(audio):
        raise EOFError

    _whisper(monkeypatch, no_frames)
    assert _send(client).json() == {"text": ""}


def test_problems_are_reported(client, monkeypatch):
    def broken(audio):
        raise ValueError("not audio")

    _whisper(monkeypatch, broken)
    assert _send(client).status_code == 422
    assert _send(client, b"").status_code == 400
    assert _send(client, b"x" * (server.settings.max_request_bytes + 1)).status_code == 413
    monkeypatch.setitem(sys.modules, "faster_whisper", None)        # not installed
    response = _send(client)
    assert response.status_code == 503 and "pip install" in response.json()["detail"]


def test_other_websites_cannot_use_it(client):
    assert _send(client, headers={"Origin": "https://evil.example"}).status_code == 403
