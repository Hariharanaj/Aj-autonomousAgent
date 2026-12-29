"""Provider failover that stays within the free cloud/local model policy."""

from typing import Iterator, List

from aj_assistant.llm.base import (
    BaseLLM,
    LLMError,
    LLMResponse,
    Message,
)


class ResilientLLM(BaseLLM):
    """
    Use a primary provider and fall back only for retryable failures.

    A blank reply counts as one: some hosted models return no text when they try to
    call a tool, and the agent would otherwise stop with an empty answer.
    """

    def __init__(self, primary: BaseLLM, fallback: BaseLLM) -> None:
        super().__init__(primary.config)
        self.primary = primary
        self.fallback = fallback

    @staticmethod
    def _for_local(messages: List[Message]) -> List[Message]:
        return [
            m if m.local_content is None else Message(role=m.role, content=m.local_content)
            for m in messages
        ]

    def chat(self, messages: List[Message]) -> LLMResponse:
        try:
            response = self.primary.chat(messages)
        except LLMError as primary_error:
            if not primary_error.retryable:
                raise
            return self.fallback.chat(self._for_local(messages))
        if not response.content.strip():
            return self.fallback.chat(self._for_local(messages))
        return response

    def stream(self, messages: List[Message]) -> Iterator[str]:
        """Fail over only before the primary has emitted any output."""
        emitted = False
        try:
            for token in self.primary.stream(messages):
                emitted = True
                yield token
        except LLMError as primary_error:
            if emitted or not primary_error.retryable:
                raise
        if not emitted:
            yield from self.fallback.stream(self._for_local(messages))

    def health_status(self) -> dict:
        primary_status = self.primary.health_status()
        fallback_status = self.fallback.health_status()
        return {
            "ok": bool(primary_status.get("ok")) or bool(fallback_status.get("ok")),
            "provider": "free-failover",
            "model": self.primary.config.model,
            "primary": primary_status,
            "fallback": fallback_status,
        }
