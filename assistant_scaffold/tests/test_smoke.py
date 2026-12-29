from aj_assistant.llm.router import ModelRouter


class DummySettings:
    models_yaml = {
        "models": {
            "coding": {"model": "coding-model"},
            "research": {"model": "research-model"},
        }
    }


def test_router_defaults_to_coding() -> None:
    router = ModelRouter(DummySettings())
    assert router.pick(mode="coding", query="fix this bug") == "coding-model"


def test_router_uses_research_mode() -> None:
    router = ModelRouter(DummySettings())
    assert router.pick(mode="research", query="research latest rust patterns") == "research-model"
