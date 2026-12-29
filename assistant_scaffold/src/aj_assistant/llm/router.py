"""
Model Router — selects free OpenRouter models for cloud inference and Ollama
as the no-key local fallback.

Fast lane:              nvidia/nemotron-3.5-lightning:free
Deep lane:              nvidia/nemotron-3-ultra-550b-a55b:free
Fallback:               local Ollama model — no paid provider fallback
"""

import re

from aj_assistant.llm.base import BaseLLM, LLMConfig
from aj_assistant.llm.resilient import ResilientLLM


FREE_FAST_MODEL = "nvidia/nemotron-3.5-lightning:free"
FREE_DEEP_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"


# Keywords that trigger the research model
_RESEARCH_KEYWORDS = {
    "research", "analyze", "analyse", "explain", "summarize", "summarise",
    "compare", "review", "paper", "survey", "what is", "why", "how does",
    "literature", "study", "evaluate",
}

# Keywords that trigger the design model
_DESIGN_KEYWORDS = {
    "design", "ui", "ux", "css", "html", "react", "component",
    "layout", "dashboard", "interface", "frontend", "style", "tailwind",
}

_DEEP_QUERY_MARKERS = {
    "build", "create a project", "scaffold", "fix the bug", "debug",
    "implement", "refactor", "migrate", "run the tests", "analyze the repo",
    "analyse the repo", "deep dive", "research", "compare", "literature",
    "on disk", "locally", "in my project", "multi-file", "autonomous",
}


def _keyword_pattern(keywords: set) -> "re.Pattern":
    """
    Match keywords at the start of a word, so "ui" is not found in "build" or
    "review" in "preview", while "components" still matches "component".
    Two-letter keywords must be whole words.
    """
    parts = [re.escape(k) + (r"\b" if len(k) <= 2 else "") for k in sorted(keywords)]
    return re.compile(r"\b(?:" + "|".join(parts) + ")")


_DESIGN_RE = _keyword_pattern(_DESIGN_KEYWORDS)
_RESEARCH_RE = _keyword_pattern(_RESEARCH_KEYWORDS)


class ModelRouter:
    """
    Routes each query to the best model (local Ollama or Cloud API).
    Supports coding, research, and design modes with keyword auto-detection.
    """

    def __init__(self, settings: object) -> None:
        self.settings = settings
        self._models_cfg = getattr(settings, "models_yaml", {}).get("models", {})
        self._ollama_url = getattr(settings, "ollama_base_url", "http://localhost:11434")

    def _model_name(self, mode: str) -> str:
        """Retrieve model name from models.yaml for the given mode."""
        aliases = {
            "coding": "deep",
            "research": "deep",
            "design": "deep",
            "voice": "fast",
            "chat": "fast",
        }
        configured_mode = aliases.get(mode, mode)
        # Keep compatibility with older/custom models.yaml files that define
        # explicit coding/research/design entries instead of fast/deep lanes.
        if configured_mode not in self._models_cfg and mode in self._models_cfg:
            configured_mode = mode
        entry = self._models_cfg.get(configured_mode, {})
        model = entry.get("model", "llama3.1:8b")
        if entry.get("provider") == "openrouter" and not model.endswith(":free"):
            return FREE_DEEP_MODEL if configured_mode == "deep" else FREE_FAST_MODEL
        return model

    def _temperature(self, mode: str) -> float:
        configured_mode = {"coding": "deep", "research": "deep", "design": "deep"}.get(mode, mode)
        return float(self._models_cfg.get(configured_mode, {}).get("temperature", 0.3))

    def _max_tokens(self, mode: str) -> int:
        configured_mode = {"coding": "deep", "research": "deep", "design": "deep"}.get(mode, mode)
        return int(self._models_cfg.get(configured_mode, {}).get("max_tokens", -1))

    def _context_tokens(self, mode: str) -> int:
        configured_mode = {"coding": "deep", "research": "deep", "design": "deep"}.get(mode, mode)
        return int(self._models_cfg.get(configured_mode, {}).get("max_context_tokens", 8192))

    def _timeout_seconds(self, mode: str) -> float:
        return float(self._models_cfg.get(mode, {}).get("timeout_seconds", 90.0))

    def _local_llm(self, deep: bool) -> BaseLLM:
        from aj_assistant.llm.ollama import OllamaLLM

        profile = "deep" if deep else "fast"
        config = LLMConfig(
            provider="ollama",
            model=self._model_name("fallback"),
            temperature=self._temperature(profile),
            max_tokens=self._max_tokens(profile),
            max_context_tokens=self._context_tokens("fallback"),
            timeout_seconds=self._timeout_seconds("fallback"),
        )
        return OllamaLLM(config=config, base_url=self._ollama_url)

    def detect_mode(self, query: str) -> str:
        """Auto-detect mode from query keywords if no explicit mode given."""
        q = query.lower()
        if _DESIGN_RE.search(q):
            return "design"
        if _RESEARCH_RE.search(q):
            return "research"
        return "coding"

    def pick(self, mode: str = "auto", query: str = "") -> str:
        """Return the model name string for the given mode."""
        if mode == "auto" or mode not in ("coding", "research", "design"):
            mode = self.detect_mode(query)
        return self._model_name(mode)

    def should_use_deep(self, query: str, mode: str = "auto") -> bool:
        """Escalate only clearly complex work, keeping normal turns fast."""
        if mode in ("research", "design"):
            return True
        q = query.lower().strip()
        return len(q) >= 600 or any(marker in q for marker in _DEEP_QUERY_MARKERS)

    def get_llm(self, mode: str = "auto", query: str = "", deep: bool = False,
                thinking: bool = True) -> BaseLLM:
        """
        Return a configured LLM instance.

        Args:
            mode:  'auto' | 'coding' | 'research' | 'design'
            query: Used for auto mode detection.
            deep:  True  → Nemotron Ultra free  — for coding/analysis
                   False → Nemotron Lightning free — for voice/quick chat
            thinking: False → skip the cloud model's hidden reasoning. Much faster,
                   and the fast model can otherwise spend its whole token limit on
                   it and return nothing. Leave it on for the agent loop: without
                   it the model makes up tool output instead of calling tools.
        """
        from aj_assistant.llm.openai_client import OpenAILLM
        import os

        if mode == "auto" or mode not in ("coding", "research", "design"):
            mode = self.detect_mode(query)

        openrouter_key = getattr(self.settings, "openrouter_api_key", "") or os.getenv("OPENROUTER_API_KEY", "")
        profile = "deep" if deep else "fast"

        if openrouter_key:
            default_model = FREE_DEEP_MODEL if deep else FREE_FAST_MODEL
            configured_model = getattr(self.settings, f"openrouter_{profile}_model", "") or ""
            model_id = (
                configured_model
                if configured_model.endswith(":free")
                else default_model
            )

            config = LLMConfig(
                provider="openrouter",
                model=model_id,
                temperature=self._temperature(profile),
                max_tokens=self._max_tokens(profile),
                max_context_tokens=self._context_tokens(profile),
                timeout_seconds=self._timeout_seconds(profile),
                extra={
                    "HTTP-Referer": "http://localhost:3000",
                    "X-Title": "AJ Assistant",
                    **({} if thinking else {"reasoning": {"enabled": False}}),
                }
            )
            primary = OpenAILLM(
                config=config,
                base_url="https://openrouter.ai/api",
                api_key=openrouter_key,
            )
            return ResilientLLM(primary=primary, fallback=self._local_llm(deep=deep))

        # ── No-key fallback: local Ollama, never a paid provider ──────────────
        return self._local_llm(deep=deep)

    def health_check(self) -> dict:
        """Returns real model routing status for the UI dashboard."""
        import os
        openrouter_key = getattr(self.settings, "openrouter_api_key", "") or os.getenv("OPENROUTER_API_KEY", "")
        configured_deep = getattr(self.settings, "openrouter_deep_model", "") or ""
        configured_fast = getattr(self.settings, "openrouter_fast_model", "") or ""
        deep_model = configured_deep if configured_deep.endswith(":free") else FREE_DEEP_MODEL
        fast_model = configured_fast if configured_fast.endswith(":free") else FREE_FAST_MODEL
        active_model = deep_model if openrouter_key else self._model_name("fallback")
        provider       = "openrouter-free" if openrouter_key else "ollama-local"
        status = {
            "fast":     {"model": fast_model, "provider": provider},
            "deep":     {"model": active_model, "provider": provider},
        }
        return {"active_provider": provider, "active_model": active_model, "models": status}

    def provider_health(self) -> dict:
        """Perform a bounded, provider-specific health check."""
        llm = self.get_llm(mode="chat", deep=True)
        return llm.health_status()
