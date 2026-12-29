from pathlib import Path
import os
from typing import Union

import yaml
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = PROJECT_ROOT / "configs"


class Settings(BaseSettings):
    app_env: str = "dev"
    app_config: str = str(CONFIG_ROOT / "app.yaml")
    model_config_path: str = str(CONFIG_ROOT / "models.yaml")

    # Ollama (local, free)
    ollama_base_url: str = "http://localhost:11434"

    # API Keys
    openrouter_api_key: str = ""  # OpenRouter — Phase 0 uses only :free models.
    openrouter_fast_model: str = "nvidia/nemotron-3.5-lightning:free"
    openrouter_deep_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    
    # Sandbox & Security
    enable_sandbox: bool = True
    # AJ_SANDBOX_IMAGE is the documented name; SANDBOX_IMAGE keeps working.
    sandbox_image: str = Field(
        default="python:3.10-slim",
        validation_alias=AliasChoices("AJ_SANDBOX_IMAGE", "SANDBOX_IMAGE", "sandbox_image"),
    )

    # Local API protection and agent context bounds.
    max_request_bytes: int = 1_048_576
    max_upload_bytes: int = 25_165_824
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60
    max_tool_output_chars: int = 12_000

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="",
        extra="ignore",
    )

    @property
    def models_yaml(self) -> dict:
        model_path = self.model_config_path or str(CONFIG_ROOT / "models.yaml")
        return _load_yaml(_resolve_path(model_path))

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    def resolve_path(self, value: str) -> Path:
        return _resolve_path(value)


def _load_yaml(path: Union[str, Path]) -> dict:
    data = Path(path)
    if not data.exists():
        return {}
    with data.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _resolve_path(value: str) -> Path:
    expanded = Path(os.path.expanduser(os.path.expandvars(value)))
    return expanded if expanded.is_absolute() else PROJECT_ROOT / expanded
