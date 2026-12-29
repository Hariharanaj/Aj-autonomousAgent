"""
OpenAI-Compatible LLM Client.
Works with OpenRouter-compatible endpoints and standard OpenAI APIs.
"""

import json
import logging
import requests
from typing import Iterator, List

from aj_assistant.llm.base import (
    BaseLLM,
    LLMConfig,
    LLMResponse,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
)


logger = logging.getLogger(__name__)


class OpenAILLM(BaseLLM):
    """Client for any API matching the OpenAI /v1/chat/completions schema."""

    def __init__(self, config: LLMConfig, base_url: str, api_key: str) -> None:
        super().__init__(config)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        
        # Google Gemini API compatibility uses /chat/completions directly on the openai path
        if "generativelanguage.googleapis.com" in self.base_url:
            self.endpoint = f"{self.base_url}/chat/completions"
        else:
            self.endpoint = f"{self.base_url}/v1/chat/completions"

        self.models_endpoint = f"{self.base_url}/v1/models"
        self.timeout = max(float(self.config.timeout_seconds), 1.0)

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        # OpenRouter specific headers
        if "HTTP-Referer" in self.config.extra:
            self.headers["HTTP-Referer"] = self.config.extra["HTTP-Referer"]
        if "X-Title" in self.config.extra:
            self.headers["X-Title"] = self.config.extra["X-Title"]

    def _prepare_payload(self, messages: List[Message], stream: bool = False) -> dict:
        msgs = [{"role": m.role, "content": m.content} for m in messages]
        payload = {
            "model": self.config.model,
            "messages": msgs,
            "temperature": self.config.temperature,
            "stream": stream,
        }
        if self.config.max_tokens > 0:
            payload["max_tokens"] = self.config.max_tokens
        if self.config.top_p != 1.0:
            payload["top_p"] = self.config.top_p
        if self.config.stop:
            payload["stop"] = self.config.stop

        payload.update({
            key: value
            for key, value in self.config.extra.items()
            if key not in {"HTTP-Referer", "X-Title"}
        })
        return payload

    def _http_error(self, response: requests.Response) -> LLMResponseError:
        status = response.status_code
        if status in (401, 403):
            message = "OpenRouter authentication was rejected. Check OPENROUTER_API_KEY."
            retryable = False
        elif status == 429:
            message = "OpenRouter rate limit reached. Retry later or use local Ollama."
            retryable = True
        elif status >= 500:
            message = f"OpenRouter upstream error (HTTP {status})."
            retryable = True
        elif status == 404:
            # Free models get withdrawn upstream while still being listed. Another
            # model can still answer, so let the local fallback take over.
            message = f"OpenRouter model {self.config.model} is not available (HTTP 404)."
            retryable = True
        else:
            message = f"OpenRouter rejected the request (HTTP {status})."
            retryable = status in (408, 409, 425)
        return LLMResponseError(
            message,
            provider=self.config.provider,
            retryable=retryable,
            code="provider_rate_limited" if status == 429 else "provider_http_error",
        )

    def _request_kwargs(self) -> dict:
        # A tuple gives connection and read bounds. TLS verification stays on;
        # disabling it would make a local assistant vulnerable to MITM attacks.
        return {
            "timeout": (10.0, self.timeout),
            "verify": True,
        }

    def chat(self, messages: List[Message]) -> LLMResponse:
        """Send a block chat request."""
        payload = self._prepare_payload(messages, stream=False)
        try:
            resp = requests.post(
                self.endpoint,
                headers=self.headers,
                json=payload,
                **self._request_kwargs(),
            )
            resp.raise_for_status()
            data = resp.json()

            choice = data["choices"][0]
            message = choice["message"]
            content = message.get("content", "")
            if content is None:
                content = ""
            finish_reason = choice.get("finish_reason", "stop")
            usage = data.get("usage", {})
            return LLMResponse(
                content=content,
                model=data.get("model", self.config.model),
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                finish_reason=finish_reason,
            )
        except requests.exceptions.Timeout as exc:
            raise LLMTimeoutError(
                f"OpenRouter request timed out after {self.timeout:.0f}s.",
                provider=self.config.provider,
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise LLMUnavailableError(
                "OpenRouter could not be reached. Check the network connection.",
                provider=self.config.provider,
            ) from exc
        except requests.exceptions.HTTPError as exc:
            response = exc.response
            if response is None:
                raise LLMResponseError(
                    "OpenRouter returned an HTTP error.",
                    provider=self.config.provider,
                ) from exc
            raise self._http_error(response) from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(
                "OpenRouter returned an invalid response.",
                provider=self.config.provider,
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise LLMUnavailableError(
                "OpenRouter request failed before a response was received.",
                provider=self.config.provider,
            ) from exc

    def stream(self, messages: List[Message]) -> Iterator[str]:
        """Stream response tokens."""
        payload = self._prepare_payload(messages, stream=True)
        try:
            with requests.post(
                self.endpoint,
                headers=self.headers,
                json=payload,
                stream=True,
                **self._request_kwargs(),
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line:
                        line = line.decode("utf-8") if isinstance(line, bytes) else str(line)
                        if not line.startswith("data: "):
                            continue
                        chunk = line[6:].strip()
                        if chunk == "[DONE]":
                            break
                        try:
                            data = json.loads(chunk)
                            if "error" in data:
                                raise LLMResponseError(
                                    "OpenRouter returned a streaming error.",
                                    provider=self.config.provider,
                                )
                            choices = data.get("choices", [])
                            if not choices:
                                continue
                            delta = choices[0].get("delta", {})
                            content = delta.get("content")
                            if content:
                                yield str(content)
                        except json.JSONDecodeError as exc:
                            raise LLMResponseError(
                                "OpenRouter returned malformed streaming data.",
                                provider=self.config.provider,
                            ) from exc
        except requests.exceptions.Timeout as exc:
            raise LLMTimeoutError(
                f"OpenRouter stream timed out after {self.timeout:.0f}s.",
                provider=self.config.provider,
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise LLMUnavailableError(
                "OpenRouter stream disconnected before completion.",
                provider=self.config.provider,
            ) from exc
        except requests.exceptions.HTTPError as exc:
            response = exc.response
            if response is None:
                raise LLMResponseError(
                    "OpenRouter returned an HTTP error while streaming.",
                    provider=self.config.provider,
                ) from exc
            raise self._http_error(response) from exc
        except requests.exceptions.RequestException as exc:
            raise LLMUnavailableError(
                "OpenRouter stream failed before completion.",
                provider=self.config.provider,
            ) from exc

    def health_status(self) -> dict:
        """Check the provider catalog without spending a chat completion."""
        try:
            response = requests.get(
                self.models_endpoint,
                headers=self.headers,
                timeout=(5.0, 5.0),
                verify=True,
            )
            response.raise_for_status()
            data = response.json()
            model_ids = {
                item.get("id")
                for item in data.get("data", [])
                if isinstance(item, dict)
            }
            return {
                "ok": True,
                "provider": self.config.provider,
                "model": self.config.model,
                "model_available": self.config.model in model_ids,
            }
        except requests.exceptions.Timeout:
            return {
                "ok": False,
                "provider": self.config.provider,
                "model": self.config.model,
                "code": "provider_timeout",
                "message": "OpenRouter health check timed out.",
            }
        except requests.exceptions.RequestException:
            return {
                "ok": False,
                "provider": self.config.provider,
                "model": self.config.model,
                "code": "provider_unavailable",
                "message": "OpenRouter health check failed.",
            }
        except (ValueError, TypeError, AttributeError):
            logger.exception("OpenRouter health response was malformed")
            return {
                "ok": False,
                "provider": self.config.provider,
                "model": self.config.model,
                "code": "provider_invalid_response",
                "message": "OpenRouter health response was invalid.",
            }
