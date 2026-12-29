"""Voice requests: wake phrase, spoken confirmation and conversation memory."""

from unittest.mock import MagicMock, patch

import pytest

from aj_assistant.agent.orchestrator import _confirmation_prompt
from aj_assistant.voice import pipeline


@pytest.mark.parametrize("heard", ["hey aj", "Hey, AJ.", " Hey A.J.!", "ok hey aj open safari"])
def test_wake_phrase(heard):
    assert pipeline._is_wake_phrase(heard)


@pytest.mark.parametrize("heard", ["", "hey", "they ajar", "aj", "hey ajax"])
def test_other_speech_does_not_wake(heard):
    assert not pipeline._is_wake_phrase(heard)


def _sse(thread_id, text):
    lines = ["event: thread_id", f"data: {thread_id}", ""]
    for part in text.split("\n"):
        lines += ["event: message", f"data: {part}", ""]
    return MagicMock(iter_lines=lambda decode_unicode: iter(lines))


def _speak_to_aj(heard, answers):
    """Run one voice request; return the payloads sent and what AJ said."""
    said, sent, replies, transcripts = [], [], iter(answers), iter(heard)

    def post(url, json, **kwargs):
        sent.append(dict(json))
        return _sse("t1", next(replies))

    with patch.object(pipeline, "speak", side_effect=lambda t, wait=False: said.append((t, wait))), \
         patch.object(pipeline, "record_and_transcribe", side_effect=lambda: next(transcripts)), \
         patch.object(pipeline.requests, "post", side_effect=post):
        pipeline._handle_request({})
    return sent, said


def test_spoken_yes_reaches_the_action_it_confirms():
    question = _confirmation_prompt("Mute system audio")
    sent, said = _speak_to_aj(["mute", "yes"], [question, "Done"])
    assert [p["query"] for p in sent] == ["mute", "yes"]
    assert "thread_id" not in sent[0] and sent[1]["thread_id"] == "t1"
    assert said[-1][0] == "Done"
    assert all(wait for _, wait in said[:-1])       # finished speaking before recording


def test_silence_does_not_confirm():
    sent, _ = _speak_to_aj(["mute", ""], [_confirmation_prompt("Mute system audio")])
    assert len(sent) == 1
