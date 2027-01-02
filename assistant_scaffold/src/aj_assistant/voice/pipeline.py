"""Low-overhead local voice loop for Aj.

Voice uses the fast free model through ``voice_mode=True``. Speech recognition
is local and optional; macOS hotkey activation remains the default so the
assistant does not keep a microphone or Whisper model active all day.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
import time
from typing import BinaryIO, Optional, Union

import requests


BACKEND_URL = os.getenv("AJ_BACKEND_URL", "http://127.0.0.1:8010").rstrip("/")
WAKE_PHRASE = os.getenv("AJ_WAKE_PHRASE", "hey aj").lower()
SAMPLE_RATE = 16_000
RECORD_SECONDS = max(int(os.getenv("AJ_RECORD_SECONDS", "5")), 1)
TTS_VOICE = os.getenv("AJ_TTS_VOICE", "Samantha")
WHISPER_MODEL = os.getenv("AJ_WHISPER_MODEL", "base.en")
LOW_POWER_MODE = os.getenv("AJ_LOW_POWER", "true").lower() == "true"


def speak(text: str, wait: bool = False) -> None:
    """
    Speak at most two short sentences. Pass wait=True before recording, or the
    microphone picks up AJ's own voice.
    """
    sentences = text.replace("\n", " ").split(". ")
    short = ". ".join(sentences[:2]).strip()[:300]
    if not short:
        return
    if not short.endswith((".", "!", "?")):
        short += "."

    def _say() -> None:
        try:
            subprocess.run(
                ["say", "-v", TTS_VOICE, short],
                capture_output=True,
                timeout=30,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            print("⚠️ macOS 'say' is unavailable; continuing without TTS.")

    if wait:
        _say()
    else:
        threading.Thread(target=_say, daemon=True).start()


def _is_wake_phrase(heard: str) -> bool:
    """Match regardless of how the phrase is punctuated: "Hey, A.J." is "hey aj"."""
    def plain(text: str) -> str:
        return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())

    heard = f" {plain(heard)} "
    return any(f" {plain(phrase)} " in heard for phrase in (WAKE_PHRASE, "hey aj"))


def transcribe(audio: Union[str, BinaryIO]) -> str:
    """Transcribe a file path or an open recording. Returns "" if nobody spoke."""
    from faster_whisper import WhisperModel

    # Loaded per call, so no speech model stays in memory while idle.
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        audio,
        language="en" if WHISPER_MODEL.endswith(".en") else None,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def transcribe_audio_file(filepath: str) -> str:
    """Transcribe one file for the voice loop, which must survive any failure."""
    try:
        return transcribe(filepath)
    except ImportError:
        print("⚠️ Voice dependencies missing: pip install -e '.[voice]'")
    except Exception as exc:
        print(f"❌ STT error: {exc}")
    return ""


def record_and_transcribe(seconds: Optional[int] = None) -> str:
    """Record one bounded microphone clip and transcribe it locally."""
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError as exc:
        print(f"⚠️ Voice dependency missing: {exc}")
        return ""

    duration = max(int(seconds or RECORD_SECONDS), 1)
    filename = ""
    try:
        print(f"🎤 Recording {duration}s...")
        audio = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
            filename = temp.name
        sf.write(filename, audio, SAMPLE_RATE)
        return transcribe_audio_file(filename)
    except Exception as exc:
        print(f"❌ Recording error: {exc}")
        return ""
    finally:
        if filename:
            try:
                os.unlink(filename)
            except FileNotFoundError:
                pass


def listen_for_wake_word_macos() -> bool:
    """Listen in short local chunks and return after hearing the wake phrase."""
    try:
        import sounddevice as sd
        import soundfile as sf
        from faster_whisper import WhisperModel
    except ImportError as exc:
        print(f"⚠️ Wake-word dependencies missing: {exc}")
        return False

    detector = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    print(f"👂 Listening for '{WAKE_PHRASE}'...")
    while True:
        filename = ""
        try:
            chunk = sd.rec(
                int(2.5 * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
            )
            sd.wait()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
                filename = temp.name
            sf.write(filename, chunk, SAMPLE_RATE)
            segments, _ = detector.transcribe(
                filename,
                language="en",
                condition_on_previous_text=False,
                vad_filter=True,
            )
            heard = " ".join(segment.text for segment in segments).lower()
            if _is_wake_phrase(heard):
                print(f"✅ Wake word detected: {heard!r}")
                return True
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"⚠️ Wake-word listener recovered from: {exc}")
            time.sleep(1)
        finally:
            if filename:
                try:
                    os.unlink(filename)
                except FileNotFoundError:
                    pass


def _query_backend(query: str, conversation: Optional[dict] = None) -> str:
    """
    Send a voice query and collect only SSE message events.
    `conversation` remembers the thread between calls. Without it, a spoken "yes"
    would start a new thread and never reach the action it confirms.
    """
    payload = {"query": query, "voice_mode": True, "deep": False}
    if conversation and conversation.get("thread_id"):
        payload["thread_id"] = conversation["thread_id"]
    response = requests.post(
        f"{BACKEND_URL}/api/chat/stream",
        json=payload,
        timeout=(3, 90),
        stream=True,
    )
    response.raise_for_status()
    pieces: list[str] = []
    current_event = "message"
    continues_event = False     # previous line was data of the same event
    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continues_event = False
            continue
        if line.startswith("event:"):
            current_event = line.partition(":")[2].strip()
        elif line.startswith("data:") and current_event == "thread_id":
            if conversation is not None:
                conversation["thread_id"] = line.partition(":")[2].strip()
        elif line.startswith("data:") and current_event == "message":
            # SSE adds exactly one space after "data:". Any further space belongs
            # to the token; stripping it would run words together.
            data = line.partition(":")[2]
            data = data[1:] if data.startswith(" ") else data
            # Extra data lines in one event stand for a newline in the text.
            if continues_event and pieces and not pieces[-1].endswith(" "):
                pieces.append(" ")
            pieces.append(data)
            continues_event = True
    return "".join(pieces).strip()


def _handle_request(conversation: dict) -> None:
    """Record one request, answer it, and take a spoken yes/no if AJ asks for one."""
    speak("Yes?", wait=True)
    query = record_and_transcribe()
    if not query:
        speak("I didn't catch that. Try again.")
        return
    answer = _query_backend(query, conversation)
    if "Should I proceed?" in answer:
        speak(answer, wait=True)
        reply = record_and_transcribe()
        if not reply:
            speak("I didn't hear a yes, so I haven't done anything.")
            return
        answer = _query_backend(reply, conversation)
    speak(answer or "I encountered an issue. Please try again.")


def run_voice_loop() -> None:
    """Run hotkey-friendly low-power mode or optional always-listening mode."""
    print("🚀 AJ Voice Pipeline started")
    if LOW_POWER_MODE:
        print("💡 Low-power mode: the microphone is off. Set AJ_LOW_POWER=false to use 'Hey AJ'.")
        while True:
            time.sleep(60)

    speak("AJ is ready. Say hey AJ to activate.", wait=True)
    conversation: dict = {}
    while True:
        try:
            if not listen_for_wake_word_macos():
                time.sleep(1)
                continue
            requests.post(f"{BACKEND_URL}/api/voice/wake", timeout=3).raise_for_status()
            _handle_request(conversation)
        except KeyboardInterrupt:
            print("\n👋 Voice pipeline stopped.")
            return
        except requests.RequestException as exc:
            print(f"❌ Backend connection error: {exc}")
            speak("Sorry, I had trouble connecting.")
            time.sleep(2)
        except Exception as exc:
            print(f"❌ Voice loop recovered from: {exc}")
            time.sleep(2)


if __name__ == "__main__":
    run_voice_loop()
