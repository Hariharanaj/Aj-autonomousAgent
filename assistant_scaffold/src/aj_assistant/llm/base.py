"""Base class for all LLM adapters used by Aj."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional


class LLMError(RuntimeError):
    """Safe, typed error raised when an LLM provider cannot complete a call."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        code: str = "provider_error",
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.code = code
        self.retryable = retryable

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "message": str(self),
            "provider": self.provider,
            "retryable": self.retryable,
        }


class LLMTimeoutError(LLMError):
    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(
            message,
            provider=provider,
            code="provider_timeout",
            retryable=True,
        )


class LLMUnavailableError(LLMError):
    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(
            message,
            provider=provider,
            code="provider_unavailable",
            retryable=True,
        )


class LLMResponseError(LLMError):
    def __init__(
        self,
        message: str,
        *,
        provider: str,
        retryable: bool = False,
        code: str = "provider_invalid_response",
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            code=code,
            retryable=retryable,
        )


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str
    # Shorter text for the local model, which reads long prompts slowly.
    # None means it gets the same content.
    local_content: Optional[str] = None


@dataclass
class LLMResponse:
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = "stop"


@dataclass
class LLMConfig:
    provider: str
    model: str
    temperature: float = 0.7
    max_tokens: int = 1024
    max_context_tokens: int = 32768  # Added for High-Context (Unlimited feel)
    top_p: float = 1.0
    stop: Optional[List[str]] = None
    timeout_seconds: float = 90.0
    extra: Dict = field(default_factory=dict)


class BaseLLM(ABC):
    """Abstract base for any LLM backend (Ollama, OpenAI-compatible, etc.)."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    @abstractmethod
    def chat(self, messages: List[Message]) -> LLMResponse:
        """Send a list of messages and return a complete response."""

    @abstractmethod
    def stream(self, messages: List[Message]) -> Iterator[str]:
        """Stream token-by-token for real-time CLI output."""

    def health(self) -> bool:
        """Quick ping to check if the backend is reachable."""
        try:
            self.chat([Message(role="user", content="ping")])
            return True
        except Exception:
            return False

    def health_status(self) -> dict:
        """Return a structured provider status without exposing credentials."""
        return {
            "ok": self.health(),
            "provider": self.config.provider,
            "model": self.config.model,
        }
