# AJ Assistant Repair and Jarvis Implementation Plan

## Goal

Build a fast, accurate, reliable personal desktop assistant with text and
voice interaction, while using only free OpenRouter model endpoints for cloud
inference. A local Ollama model is the offline fallback. No paid provider is
used by the text router.

## Model policy

| Lane | Default model | Use |
| --- | --- | --- |
| Fast | `nvidia/nemotron-3.5-lightning:free` | Regular chat, voice turns, short tool decisions |
| Deep | `nvidia/nemotron-3-ultra-550b-a55b:free` | Complex coding, analysis, planning, research |
| Local fallback | `llama3.1:8b` through Ollama | No OpenRouter key, offline development, rate-limit fallback |

The router rejects OpenRouter model IDs that do not end in `:free`. Free
endpoints are rate-limited and should not receive confidential personal data.

## Phase 0 — Configuration and startup foundation (complete)

- Make configuration paths resolve from the project root rather than the
  process working directory.
- Add explicit fast/deep free-model configuration and a local Ollama fallback.
- Remove paid-provider fallback behavior from the text model router.
- Add runtime dependencies that the API imports (`sse-starlette`, `httpx`,
  `requests`, `urllib3`, Docker client, and OTLP exporter).
- Add a clean `.env.example`, backend setup instructions, and generated-file
  ignores.
- Make `make lint` work without writing bytecode into the system cache.
- Make launchd use the project virtualenv and source path.
- Add tests for free-lane selection, paid-model rejection, and local fallback.
- Fail closed on the legacy paid vision integrations until a free vision lane
  is verified.

Validation: the baseline backend suite passed, Python AST lint passed, and both
launchd plists passed `plutil -lint`; the complete repair suite now has 39
passing tests.

## Phase 1 — Runtime reliability (complete)

Completed in the first Phase 1 pass:

- Add typed provider errors and bounded OpenRouter/Ollama request timeouts.
- Keep TLS verification enabled and remove provider error text from assistant
  messages.
- Add stable JSON error responses, request IDs, structured SSE error events,
  cancellation logging, and guaranteed memory cleanup.
- Add provider catalog health checks plus workspace and Docker dependency
  status to `/api/health`.
- Move blocking provider streams, NLU classification, action execution, and
  document parsing/indexing off the FastAPI event loop.
- Add hard timeouts to local and Docker-backed shell execution.
- Fail over transient free-endpoint failures to local Ollama without hiding
  authentication errors.
- Add bounded request/upload sizes and a process-local rate limiter.
- Bound chunked uploads as they are written, not only through Content-Length.
- Add regression coverage for provider failures, fallback, fast intents, rate
  limiting, tool output bounds, and graph tool execution.
- Keep the currently disabled vision endpoint because no verified free
  OpenRouter vision lane has been approved for this project yet.

## Phase 2 — Agent core

Important reliability work completed:

- Add deterministic fast paths for greetings, time, weather, clipboard,
  running-apps, screenshots, and mute/unmute so ordinary requests do not spend
  a classifier round trip.
- Normalize model-generated actions against an application allowlist; unknown
  actions safely become conversational responses.
- Support file_edit in the graph agent and verify it with the same filesystem
  snapshot protocol as file_write.
- Bound tool results before they re-enter the model context and classify common
  tool failure prefixes as retryable observations.

- Consolidate prompt sources into versioned system, voice, coding, and tool
  prompts.
- Add explicit intent routing: chat, action, coding, research, and design.
- Use confirmation gates for destructive actions, external messages, and
  desktop control.
- Keep structured tool schemas in application code because the selected free
  Nemotron endpoints do not guarantee provider-side structured output.
- Add retry budgets, tool result limits, cancellation, and idempotency keys.

## Phase 3 — Memory and retrieval

- Define short-term conversation memory, durable preferences, and project
  memory separately.
- Add explicit user controls to inspect, correct, export, and delete memory.
- Index repositories incrementally and show retrieval provenance in answers.
- Keep private/local memory separate from data sent to a free cloud endpoint.

## Phase 4 — Voice experience

Important reliability work completed:

- Remove duplicate voice-pipeline definitions so one implementation is active.
- Use the correct /api/chat/stream query field and collect only SSE message
  events; status, warning, and done events are not spoken as assistant text.
- Clean up temporary recordings and recover from missing dependencies,
  microphone errors, backend errors, and TTS failures.

- Use a local wake-word/VAD path and push-to-talk fallback.
- Use local speech-to-text where possible; send only the final text turn to
  the selected model lane.
- Use the fast lane for conversational voice turns and escalate to deep only
  when the intent classifier detects a complex task.
- Stream partial responses, interrupt speech on user barge-in, and keep voice
  state independent from chat history persistence.
- Add microphone permission checks, device selection, and offline behavior.

## Phase 5 — Desktop Jarvis behavior

- Implement a small allowlisted action catalog instead of unrestricted desktop
  automation by default.
- Require confirmation for file deletion, purchases, messages, credentials,
  and screen/image transmission.
- Add a visible activity log and a kill switch.
- Make launchd installation idempotent and include status/stop/restart commands.

## Phase 6 — Evaluation and release hardening

- Create a regression set for factual answers, tool choice, coding changes,
  voice transcription, latency, and unsafe requests.
- Track fast/deep selection accuracy, first-token latency, completion latency,
  tool failure recovery, and hallucinated actions.
- Test rate limiting and local fallback with network disabled.
- Add CI checks for Python, frontend, plist validity, secrets, and dependency
  drift.
- Only then enable automatic startup by default.

## Definition of done

AJ should answer ordinary prompts quickly, escalate difficult work predictably,
never silently switch to a paid provider, explain or confirm risky actions,
recover from provider/tool failures, and remain useful in local-only mode.
