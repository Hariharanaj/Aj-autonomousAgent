"""
Observability — OpenTelemetry + Arize Phoenix tracing.

Design rules:
  1. Phoenix is OPTIONAL. Any failure is silently caught — never crashes the server.
  2. Phoenix only starts in the uvicorn worker process, NOT in the watchfiles
     reloader parent (which would launch it twice and exhaust the gRPC port).
  3. setup_observability() is idempotent — safe to call multiple times.
"""
from __future__ import annotations

import os
import threading
from typing import Optional

# ── Guards ────────────────────────────────────────────────────────────────────
_setup_done = False
_phoenix_thread: Optional[threading.Thread] = None


def _is_reloader_process() -> bool:
    """
    uvicorn --reload forks a reloader parent then a worker child.
    The worker child has WATCHFILES_CHANGES set in its environment;
    the parent does not. We only want Phoenix in the worker.
    """
    # uvicorn sets this env var inside the reloaded worker
    return "WATCHFILES_CHANGES" not in os.environ and os.environ.get("_UVICORN_WORKER") != "1"


def _start_phoenix_background() -> None:
    """Start Phoenix in a daemon thread. Failures are fully swallowed."""
    global _phoenix_thread
    if _phoenix_thread is not None and _phoenix_thread.is_alive():
        return

    def _run() -> None:
        try:
            import phoenix as px  # type: ignore
            # Disable gRPC if the port is already busy — use HTTP-only mode
            os.environ.setdefault("PHOENIX_GRPC_PORT", "0")  # 0 = disabled
            print("🔭 Starting Arize Phoenix Observability UI on http://localhost:6006")
            px.launch_app()
        except Exception as exc:
            print(f"⚠️  Phoenix observability skipped: {exc}")

    _phoenix_thread = threading.Thread(target=_run, daemon=True, name="phoenix-ui")
    _phoenix_thread.start()


def setup_observability() -> None:
    """
    Configure OpenTelemetry tracing → Phoenix.

    Safe to call multiple times (idempotent).
    Never raises — all exceptions are caught so server startup is unaffected.
    """
    global _setup_done
    if _setup_done:
        return
    _setup_done = True

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        tracer_provider = TracerProvider()
        endpoint = os.environ.get(
            "PHOENIX_COLLECTOR_ENDPOINT", "http://127.0.0.1:6006/v1/traces"
        )
        exporter = OTLPSpanExporter(endpoint=endpoint)
        tracer_provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(tracer_provider)
        print("✅ Observability configured (OpenTelemetry → Phoenix).")
    except Exception as exc:
        print(f"⚠️  Observability setup skipped: {exc}")

    # Only launch Phoenix inside the actual uvicorn worker, not the reloader shell
    if not _is_reloader_process():
        _start_phoenix_background()
