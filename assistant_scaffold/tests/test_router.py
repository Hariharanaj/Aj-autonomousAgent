from aj_assistant.llm.router import ModelRouter


MODELS = {
    "models": {
        "fast": {
            "provider": "openrouter",
            "model": "nvidia/nemotron-3.5-lightning:free",
            "max_tokens": 1024,
            "max_context_tokens": 32768,
            "temperature": 0.3,
        },
        "deep": {
            "provider": "openrouter",
            "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
            "max_tokens": 8192,
            "max_context_tokens": 131072,
            "temperature": 0.2,
        },
        "fallback": {
            "provider": "ollama",
            "model": "llama3.1:8b",
            "max_tokens": 4096,
            "max_context_tokens": 8192,
            "temperature": 0.3,
        },
    }
}


class CloudSettings:
    openrouter_api_key = "test-key"
    openrouter_fast_model = "nvidia/nemotron-3.5-lightning:free"
    openrouter_deep_model = "nvidia/nemotron-3-ultra-550b-a55b:free"
    ollama_base_url = "http://localhost:11434"
    models_yaml = MODELS


class LocalSettings:
    openrouter_api_key = ""
    ollama_base_url = "http://localhost:11434"
    models_yaml = MODELS


def test_free_openrouter_fast_and_deep_lanes() -> None:
    router = ModelRouter(CloudSettings())

    fast = router.get_llm(mode="chat", deep=False)
    deep = router.get_llm(mode="coding", deep=True)

    assert fast.config.provider == "openrouter"
    assert fast.config.model == "nvidia/nemotron-3.5-lightning:free"
    assert fast.config.max_context_tokens == 32768
    assert deep.config.provider == "openrouter"
    assert deep.config.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert deep.config.max_context_tokens == 131072


def test_non_free_openrouter_override_is_rejected() -> None:
    settings = CloudSettings()
    settings.openrouter_deep_model = "some/paid-model"

    router = ModelRouter(settings)
    llm = router.get_llm(mode="coding", deep=True)

    assert llm.config.model == "nvidia/nemotron-3-ultra-550b-a55b:free"


def test_missing_key_uses_local_fallback() -> None:
    router = ModelRouter(LocalSettings())

    llm = router.get_llm(mode="chat", deep=False)
    deep_llm = router.get_llm(mode="coding", deep=True)

    assert llm.config.provider == "ollama"
    assert llm.config.model == "llama3.1:8b"
    assert deep_llm.config.provider == "ollama"
    assert deep_llm.config.model == "llama3.1:8b"


def test_complexity_detector_preserves_fast_regular_turns() -> None:
    router = ModelRouter(LocalSettings())

    assert router.should_use_deep("what is async await") is False
    assert router.should_use_deep("fix the bug in my project and run the tests") is True
    assert router.should_use_deep("compare these architectures") is True
