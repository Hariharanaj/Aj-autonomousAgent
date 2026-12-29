"""Ollama adapter — runs models locally on Apple M4, completely free."""

import json
import socket
from typing import Iterator, List

import urllib.request
import urllib.error

from aj_assistant.llm.base import (
    BaseLLM,
    LLMConfig,
    LLMResponse,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
)

# Ollama's default unloads the model after 5 idle minutes, and loading it and
# re-reading AJ's instructions takes about 30 s. The cost is that the model's memory
# stays in use for this long after the last local reply.
_KEEP_ALIVE = "20m"


class OllamaLLM(BaseLLM):
    """
    Calls the local Ollama HTTP API (http://localhost:11434).
    No API key required. Runs the configured local Ollama model on-device.
    """

    def __init__(self, config: LLMConfig, base_url: str = "http://localhost:11434") -> None:
        super().__init__(config)
        self.base_url = base_url.rstrip("/")
        self._chat_url = f"{self.base_url}/api/chat"
        self._tags_url = f"{self.base_url}/api/tags"
        self.timeout = max(float(self.config.timeout_seconds), 1.0)

    def _build_payload(self, messages: List[Message], stream: bool = False) -> dict:
        return {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": stream,
            "keep_alive": _KEEP_ALIVE,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
                "num_ctx": self.config.max_context_tokens,
                "top_p": self.config.top_p,
            },
        }

    def chat(self, messages: List[Message]) -> LLMResponse:
        """Send messages and return a complete LLMResponse."""
        payload = self._build_payload(messages, stream=False)
        data = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            self._chat_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                if not isinstance(body, dict):
                    raise LLMResponseError(
                        "Ollama returned an invalid response.",
                        provider=self.config.provider,
                    )
                content = body.get("message", {}).get("content", "")
                return LLMResponse(
                    content=content,
                    model=self.config.model,
                    input_tokens=body.get("prompt_eval_count", 0),
                    output_tokens=body.get("eval_count", 0),
                    finish_reason=body.get("done_reason", "stop"),
                )
        except (socket.timeout, TimeoutError) as exc:
            raise LLMTimeoutError(
                f"Ollama request timed out after {self.timeout:.0f}s.",
                provider=self.config.provider,
            ) from exc
        except urllib.error.HTTPError as exc:
            raise LLMResponseError(
                f"Ollama rejected the request (HTTP {exc.code}).",
                provider=self.config.provider,
                retryable=exc.code >= 500,
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMUnavailableError(
                f"Ollama is unavailable at {self.base_url}. Run `ollama serve`.",
                provider=self.config.provider,
            ) from exc
        except (AttributeError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(
                "Ollama returned an invalid response.",
                provider=self.config.provider,
            ) from exc

    def stream(self, messages: List[Message]) -> Iterator[str]:
        """Stream tokens one-by-one for real-time terminal output."""
        payload = self._build_payload(messages, stream=True)
        data = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            self._chat_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise LLMResponseError(
                            "Ollama returned malformed streaming data.",
                            provider=self.config.provider,
                        ) from exc
                    if not isinstance(chunk, dict):
                        raise LLMResponseError(
                            "Ollama returned an invalid streaming chunk.",
                            provider=self.config.provider,
                        )
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break
        except (socket.timeout, TimeoutError) as exc:
            raise LLMTimeoutError(
                f"Ollama stream timed out after {self.timeout:.0f}s.",
                provider=self.config.provider,
            ) from exc
        except urllib.error.HTTPError as exc:
            raise LLMResponseError(
                f"Ollama rejected the streaming request (HTTP {exc.code}).",
                provider=self.config.provider,
                retryable=exc.code >= 500,
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMUnavailableError(
                f"Ollama stream is unavailable at {self.base_url}.",
                provider=self.config.provider,
            ) from exc

    def list_models(self) -> List[str]:
        """Return all models currently pulled in Ollama."""
        try:
            with urllib.request.urlopen(self._tags_url, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return [m["name"] for m in body.get("models", [])]
        except Exception:
            return []

    def health(self) -> bool:
        """Return True if Ollama is running and the model is available."""
        available = self.list_models()
        # Check if our model (or a version of it) is pulled
        model_base = self.config.model.split(":")[0]
        return any(model_base in m for m in available)

    def health_status(self) -> dict:
        """Check Ollama reachability and whether the configured model is pulled."""
        try:
            with urllib.request.urlopen(self._tags_url, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            model_names = [
                item.get("name")
                for item in body.get("models", [])
                if isinstance(item, dict)
            ]
            model_base = self.config.model.split(":")[0]
            model_available = any(
                name == self.config.model or str(name).split(":")[0] == model_base
                for name in model_names
            )
            return {
                "ok": True,
                "provider": self.config.provider,
                "model": self.config.model,
                "model_available": model_available,
            }
        except (socket.timeout, TimeoutError):
            return {
                "ok": False,
                "provider": self.config.provider,
                "model": self.config.model,
                "code": "provider_timeout",
                "message": "Ollama health check timed out.",
            }
        except urllib.error.URLError:
            return {
                "ok": False,
                "provider": self.config.provider,
                "model": self.config.model,
                "code": "provider_unavailable",
                "message": "Ollama is not reachable.",
            }
        except (ValueError, TypeError, AttributeError):
            return {
                "ok": False,
                "provider": self.config.provider,
                "model": self.config.model,
                "code": "provider_invalid_response",
                "message": "Ollama health response was invalid.",
            }
