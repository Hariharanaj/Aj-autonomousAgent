"""
Phase 5 — Aj Backend API Server

FastAPI server exposing Aj as a local SSE API.
Memory backend: MemoryManager (aiosqlite + Qdrant).
"""

import asyncio
import io
import json
import logging
import uuid
import time
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel
import os

import aiofiles

from aj_assistant.config import Settings
from aj_assistant.agent.orchestrator import AgentOrchestrator
from aj_assistant.memory.manager import MemoryManager, KEEP_RECENT
from aj_assistant.retrieval.service import RetrievalService
from aj_assistant.observability import setup_observability
from aj_assistant.ingestion.parser import parse_file
from aj_assistant.llm.base import LLMError
from aj_assistant.api.limits import SlidingWindowRateLimiter

# Initialize observability right away
setup_observability()

logger = logging.getLogger("aj.api")

app = FastAPI(title="Aj Assistant API", version="1.0.0")

# This API can run actions on the Mac and has no login, so only AJ's own frontends
# may call it from a browser context.
ALLOWED_ORIGINS = [
    "http://localhost:3000",       # aj-ui, next dev, tauri dev
    "http://127.0.0.1:3000",
    "tauri://localhost",           # packaged desktop app (macOS, Linux)
    "http://tauri.localhost",      # packaged desktop app (Windows)
    "https://tauri.localhost",
]
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]

settings = Settings()

# In-memory wake signal flag (set by voice pipeline, polled by frontend)
_wake_triggered: bool = False
_rate_limiter = SlidingWindowRateLimiter()


def _error_payload(exc: Exception, request_id: str) -> dict:
    """Build a stable public error shape without leaking provider details."""
    if isinstance(exc, LLMError):
        error = exc.as_dict()
    else:
        error = {
            "code": "internal_error",
            "message": "AJ could not complete the request.",
            "retryable": True,
        }
    error["request_id"] = request_id
    return {"error": error}


def _dependency_status() -> dict:
    """Check local dependencies without initializing long-lived services."""
    workspace = Path(settings.project_root)
    storage = {
        "ok": workspace.is_dir() and os.access(workspace, os.W_OK),
        "path": str(workspace),
    }

    docker_status = {"ok": False, "message": "Docker is unavailable."}
    try:
        import docker

        client = docker.from_env()
        try:
            client.ping()
            docker_status = {"ok": True, "message": "Docker is reachable."}
        finally:
            client.close()
    except Exception:
        # Docker is optional for chat, but its state should be visible.
        pass

    return {"storage": storage, "docker": docker_status}


# ── Pydantic Models ───────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str
    mode: str = "auto"
    deep: bool = False           # True = Nemotron Ultra free, False = Lightning free
    voice_mode: bool = False     # True = use fast model + short context
    thread_id: Optional[str] = None

class IndexRequest(BaseModel):
    path: str


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health_check():
    from aj_assistant.llm.router import ModelRouter

    router = ModelRouter(settings)
    provider = router.provider_health()
    dependencies = _dependency_status()
    healthy = bool(provider.get("ok")) and bool(provider.get("model_available", True))
    healthy = healthy and dependencies["storage"]["ok"]
    return {
        "status": "ok" if healthy else "degraded",
        "message": "Aj Backend is running.",
        "routing": router.health_check(),
        "provider": provider,
        "dependencies": dependencies,
    }


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    request.state.request_id = request_id
    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "Unhandled request failure",
            extra={"request_id": request_id, "path": request.url.path},
        )
        raise
    response.headers["X-Request-ID"] = request_id
    return response


@app.middleware("http")
async def request_guard_middleware(request: Request, call_next):
    """Reject oversized requests and accidental local request storms early."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    guard_headers = {"X-Request-ID": request_id}
    if request.method in {"POST", "PUT", "PATCH"}:
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                length = int(content_length)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"code": "invalid_content_length", "message": "Invalid Content-Length header."}},
                    headers=guard_headers,
                )
            limit = settings.max_upload_bytes if request.url.path == "/api/upload" else settings.max_request_bytes
            if length > limit:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "code": "request_too_large",
                            "message": f"Request exceeds the {limit:,}-byte limit.",
                            "retryable": False,
                        }
                    },
                    headers=guard_headers,
                )

        if request.url.path not in {"/api/health", "/api/voice/status"}:
            client_key = request.client.host if request.client else "local"
            allowed, retry_after = _rate_limiter.check(
                client_key,
                settings.rate_limit_requests,
                settings.rate_limit_window_seconds,
            )
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": {
                            "code": "rate_limited",
                            "message": "Too many requests. Please retry shortly.",
                            "retryable": True,
                        }
                    },
                    headers={**guard_headers, "Retry-After": str(retry_after)},
                )
    return await call_next(request)


@app.middleware("http")
async def origin_guard_middleware(request: Request, call_next):
    """
    Refuse requests made by other websites. CORS alone only hides the response;
    "simple" requests such as form posts would still be executed.
    Local non-browser clients (voice pipeline, curl) send no Origin and are allowed.
    """
    origin = request.headers.get("origin")
    if origin is not None and origin not in ALLOWED_ORIGINS:
        return JSONResponse(
            status_code=403,
            content={
                "error": {
                    "code": "origin_not_allowed",
                    "message": "This origin may not use the AJ API.",
                    "retryable": False,
                }
            },
        )
    return await call_next(request)


# Middleware added last runs first. CORS wraps the guards above so the UI can read
# their error messages; the host check comes first of all and stops DNS rebinding,
# where a website points its own domain name at 127.0.0.1.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,       # the UI sends no cookies
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)


@app.exception_handler(LLMError)
async def llm_error_handler(request: Request, exc: LLMError):
    request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
    logger.warning(
        "LLM provider failure: %s",
        exc,
        extra={"request_id": request_id, "provider": exc.provider, "code": exc.code},
    )
    return JSONResponse(
        status_code=503 if exc.retryable else 502,
        content=_error_payload(exc, request_id),
        headers={"X-Request-ID": request_id},
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
    logger.exception(
        "Unhandled application failure",
        extra={"request_id": request_id, "path": request.url.path},
    )
    return JSONResponse(
        status_code=500,
        content=_error_payload(exc, request_id),
        headers={"X-Request-ID": request_id},
    )


# ── Voice Wake Signal (used by voice pipeline + Tauri) ───────────────────────

@app.post("/api/voice/wake")
async def voice_wake():
    """
    Called by the voice pipeline when 'Hey AJ' is detected.
    Sets a flag that the frontend polls every 300ms.
    The frontend then shows the overlay + mic animation.
    """
    global _wake_triggered
    _wake_triggered = True
    return {"triggered": True}

@app.get("/api/voice/status")
async def voice_status():
    """Frontend polls this endpoint to know when to show the overlay."""
    global _wake_triggered
    triggered = _wake_triggered
    _wake_triggered = False     # Auto-reset after one read
    return {"triggered": triggered}


@app.post("/api/voice/transcribe")
async def voice_transcribe(audio: UploadFile = File(...)):
    """
    Turn a recording from the UI's microphone button into text, on this Mac.
    The recording is only held in memory. This never runs the request itself: the
    UI sends the text through /api/chat/stream like anything typed.
    """
    data = await audio.read(settings.max_request_bytes + 1)
    if len(data) > settings.max_request_bytes:
        raise HTTPException(status_code=413, detail="That recording is too long.")
    if not data:
        raise HTTPException(status_code=400, detail="The recording was empty.")

    from aj_assistant.voice.pipeline import transcribe
    try:
        text = await asyncio.to_thread(transcribe, io.BytesIO(data))
    except EOFError:            # a recording with no sound in it at all
        text = ""
    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="Voice isn't installed. In assistant_scaffold, run: .venv/bin/python -m pip install -e '.[voice]'",
        )
    except Exception:
        logger.exception("Transcription failed")
        raise HTTPException(status_code=422, detail="AJ couldn't read that recording.")
    return {"text": text}


# ── Threads ───────────────────────────────────────────────────────────────────

@app.get("/api/threads")
async def get_threads():
    """List all available chat sessions for the UI sidebar."""
    async with await MemoryManager.create() as mem:
        threads = await mem.list_threads()
    return {"threads": threads}


@app.get("/api/threads/{thread_id}")
async def get_thread_history(thread_id: str):
    """Get the full history for a specific chat session."""
    async with await MemoryManager.create(session_id=thread_id) as mem:
        history = await mem.get_history()
    return {"history": history}


@app.delete("/api/threads/{thread_id}")
async def delete_thread_history(thread_id: str):
    """Clear a chat session."""
    async with await MemoryManager.create(session_id=thread_id) as mem:
        await mem.clear_session()
    return {"status": "cleared", "thread_id": thread_id}


# ── Memory Status ─────────────────────────────────────────────────────────────

@app.get("/api/memory/{thread_id}")
async def get_memory_status(thread_id: str):
    """Return memory stats for a thread."""
    async with await MemoryManager.create(session_id=thread_id) as mem:
        history = await mem.get_history()
        raw_msgs = [m for m in history if not m.get("content", "").startswith("[MEMORY CONTEXT")]
        summary  = await mem.get_dream_summary()
        should_dream = await mem.needs_dream()
    return {
        "thread_id":         thread_id,
        "message_count":     len(raw_msgs),
        "dream_recommended": should_dream,
        "has_dream_summary": summary is not None,
        "summary_preview":   (summary[:200] + "...") if summary and len(summary) > 200 else summary,
    }


# ── Dream Compression ─────────────────────────────────────────────────────────

@app.post("/api/dream/{thread_id}")
async def trigger_dream(thread_id: str):
    """
    Trigger Dream memory compression for a thread.
    Compresses old messages into a markdown summary via LLM.
    """
    from aj_assistant.llm.router import ModelRouter
    router = ModelRouter(settings)
    llm    = router.get_llm(mode="coding", thinking=False)

    t0 = time.time()
    async with await MemoryManager.create(session_id=thread_id) as mem:
        should_dream = await mem.needs_dream()
        if not should_dream:
            recent = await mem.get_recent(200)
            raw_count = len(recent)
            return {
                "status": "skipped",
                "reason": (
                    f"Only {raw_count} messages — need more than {KEEP_RECENT} "
                    "to compress. Keep chatting!"
                ),
            }
        before_count = len(await mem.get_recent(300))
        summary = await mem.compress_history(llm)

    if not summary:
        return {"status": "error", "reason": "LLM returned an empty summary — try again."}

    elapsed = time.time() - t0
    reduction = round((1 - KEEP_RECENT / max(before_count, 1)) * 100)
    stats_str = (
        f"💤 Dream complete — compressed {before_count} messages → {KEEP_RECENT} active + summary\n"
        f"   Memory reduction: {reduction}%  |  Summary: {len(summary)} chars  |  Time: {elapsed:.1f}s"
    )

    return {
        "status":          "success",
        "thread_id":       thread_id,
        "before_count":    before_count,
        "after_count":     KEEP_RECENT,
        "summary_chars":   len(summary),
        "elapsed_seconds": round(elapsed, 2),
        "stats":           stats_str,
        "summary_preview": summary[:300] + ("..." if len(summary) > 300 else ""),
    }


# ── Chat Stream ───────────────────────────────────────────────────────────────

@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """
    Main chat endpoint using Server-Sent Events (SSE).
    Stage 3: document context is injected into the system prompt
    by orchestrator.stream_handle() via memory.build_document_context_block().
    """
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
    thread_id = req.thread_id or str(uuid.uuid4())

    # Create MemoryManager for this thread
    mem = await MemoryManager.create(session_id=thread_id)

    try:
        orchestrator     = await asyncio.to_thread(
            lambda: AgentOrchestrator(settings=settings)
        )
    except BaseException:
        await mem.close()
        raise
    orchestrator._memory = mem

    payload = {
        "query": req.query,
        "mode": req.mode,
        "deep": req.deep and not req.voice_mode,
    }

    async def generate_events():
        yield {"event": "thread_id", "data": str(thread_id)}
        try:
            async for token in orchestrator.stream_handle(payload):
                if token:
                    yield {"event": "message", "data": str(token)}

            if await mem.needs_dream():
                yield {
                    "event": "dream_warning",
                    "data":  (
                        "💤 Memory is getting full. "
                        "Run Dream compression to keep Aj's context sharp."
                    )
                }

            yield {"event": "done", "data": "[DONE]"}
        except asyncio.CancelledError:
            logger.info(
                "Chat stream cancelled",
                extra={"request_id": request_id, "thread_id": thread_id},
            )
            raise
        except Exception as exc:
            logger.exception(
                "Chat stream failed",
                extra={"request_id": request_id, "thread_id": thread_id},
            )
            yield {
                "event": "error",
                "data": json.dumps(_error_payload(exc, request_id)["error"]),
            }
            yield {"event": "done", "data": "[DONE]"}
        finally:
            await mem.close()

    return EventSourceResponse(
        generate_events(),
        headers={"X-Request-ID": request_id},
    )


# ── RAG Index ─────────────────────────────────────────────────────────────────

@app.post("/api/index")
def index_project(req: IndexRequest):
    """Trigger the RAG background indexer from the UI."""
    svc   = RetrievalService()
    stats = svc.index_project(req.path, verbose=False)
    if "error" in stats:
        return {"status": "error", "error": stats["error"]}
    return {
        "status":        "success",
        "files_indexed": stats["files_indexed"],
        "chunks_added":  stats["chunks_added"],
        "total_chunks":  svc.count(),
    }


# ── Document Upload (Stage 1 → Stage 3 pipeline) ─────────────────────────

@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    thread_id: Optional[str] = Form(None),
):
    """
    Stage 1 — File Ingestion & Parsing.

    Pipeline:
      1. Save uploaded file to /tmp/aj_uploads/
      2. parse_file() extracts text/images by type (PDF/Excel/Word/Image/text)
      3. Save extracted content to MemoryManager session_documents (for Stage 3)
      4. Also index into Qdrant RAG for large-document retrieval (Stage 5)
      5. Return preview + metadata to frontend
    """
    temp_dir = "/tmp/aj_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    original_filename = Path(file.filename or "upload.bin").name
    file_path = os.path.join(temp_dir, f"{uuid.uuid4().hex}-{original_filename}")
    mem = None

    try:
        # Save uploaded bytes in bounded chunks so chunked requests without a
        # Content-Length header cannot bypass the request guard.
        async with aiofiles.open(file_path, "wb") as buf:
            total = 0
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds the {settings.max_upload_bytes:,}-byte limit.",
                    )
                await buf.write(chunk)

        # ── Stage 1: Parse the file ─────────────────────────────────────
        parsed = await asyncio.to_thread(parse_file, file_path)
        parsed.filename = original_filename

        # ── Stage 3: Save to session memory for context injection ───────
        sid = thread_id or "default"
        mem = await MemoryManager.create(session_id=sid)
        if parsed.text:
            await mem.save_document(
                filename       = original_filename,
                content        = parsed.text,
                file_type      = parsed.file_type,
                metadata       = parsed.metadata,
                token_estimate = parsed.token_estimate,
            )

        # ── Stage 5: Index without blocking the event loop ──────────────
        qdrant_chunks = 0
        if parsed.text:
            try:
                svc = await asyncio.to_thread(RetrievalService)
                # Index only this upload, using the text already parsed above.
                qdrant_chunks = await asyncio.to_thread(
                    svc.index_document, original_filename, parsed.text
                )
            except Exception:
                logger.exception("Document RAG indexing failed")

        preview = parsed.text[:500] if parsed.text else ""
        has_vision = len(parsed.images) > 0
        return {
            "status":          "success",
            "filename":        original_filename,
            "file_type":       parsed.file_type,
            "token_estimate":  parsed.token_estimate,
            "is_large":        parsed.is_large,
            "has_vision":      has_vision,
            "qdrant_chunks":   qdrant_chunks,
            "metadata":        parsed.metadata,
            "preview":         preview,
            "message":         (
                f"✅ Parsed {original_filename} — {parsed.token_estimate:,} tokens"
                + (" | Vision blocks attached" if has_vision else "")
                + (" | Large doc → RAG mode" if parsed.is_large else " | Inline mode")
            ),
        }
    finally:
        if mem is not None:
            await mem.close()
        try:
            os.remove(file_path)
        except FileNotFoundError:
            pass


# ── Vision Chat (Stage 3 — Image + Question) ──────────────────────────────

@app.post("/api/chat/vision")
async def chat_vision(
    file:      UploadFile = File(...),
    query:     str        = Form(...),
    thread_id: Optional[str] = Form(None),
):
    """
    Stage 3 — Image + Question via the legacy vision integration.

    The image skips text parsing (Stage 1) and goes straight to the
    vision encoder reads it pixel-by-pixel alongside the user's question.
    The legacy paid-provider implementation is intentionally disabled in
    Phase 0; a free OpenRouter vision lane must be verified before enabling it.
    """
    raise HTTPException(
        status_code=503,
        detail=(
            "Vision chat is disabled in Phase 0. The previous paid-provider "
            "path is blocked until a free OpenRouter vision lane is verified."
        ),
    )

# ── Autonomous Tasks (Temporal) ──────────────────────────────────────────────

@app.post("/api/autonomous-task")
async def autonomous_task(payload: dict) -> dict:
    """
    Queue a task that the agent runs unattended, tools included.

    The caller must send "confirmed": true, and should do so only after the user
    has approved this exact task. Nothing asks again once it is queued.
    """
    # Only a literal true counts: "false", "no" and 1 are all truthy or equal to it.
    if payload.get("confirmed") is not True:
        return JSONResponse(
            status_code=409,
            content={
                "error": {
                    "code": "confirmation_required",
                    "message": (
                        "This task runs without further approval. Show it to the user, "
                        'then resend it with "confirmed": true.'
                    ),
                    "retryable": False,
                },
                "task": payload.get("task", ""),
            },
        )
    payload = {k: v for k, v in payload.items() if k != "confirmed"}

    from temporalio.client import Client
    from aj_assistant.temporal.workflows import AutonomousAgentWorkflow

    _TEMPORAL_HOST = os.environ.get("TEMPORAL_HOST", "localhost:7233")
    try:
        client  = await Client.connect(_TEMPORAL_HOST)
        task_id = f"aj-task-{uuid.uuid4().hex[:8]}"
        await client.start_workflow(
            AutonomousAgentWorkflow.run,
            payload,
            id=task_id,
            task_queue="aj-autonomous-tasks",
        )
        return {
            "status":      "queued",
            "task_id":     task_id,
            "message":     "Task submitted to Temporal successfully.",
            "temporal_ui": "http://localhost:8233",
        }
    except Exception as e:
        return {
            "status": "failed",
            "error":  f"Failed to connect to Temporal: {e}. Is 'temporal server start-dev' running?",
        }


# ── Entry Point ───────────────────────────────────────────────────────────────

def start():
    """Start the server locally on port 8010"""
    import uvicorn
    uvicorn.run("aj_assistant.api.server:app", host="127.0.0.1", port=8010, reload=True)
