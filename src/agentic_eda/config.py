from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProviderConfig:
    name: str = "ollama"
    model: str = "mistral"
    temperature: float = 0.1
    request_timeout: int = 120
    ollama_base_url: str = "http://localhost:11434"
    api_key_env: str = ""


@dataclass
class GuardrailConfig:
    max_rows: int = 200_000
    max_columns: int = 300
    max_prompt_chars: int = 50_000
    max_output_files: int = 200
    execution_timeout_seconds: int = 90
    allow_fallback_on_failure: bool = True
    blocked_call_tokens: list[str] = field(default_factory=list)
    blocked_module_tokens: list[str] = field(default_factory=list)
    allowed_import_roots: list[str] = field(default_factory=list)


@dataclass
class PromptConfig:
    coder_system_role: str = "You are a senior data scientist and Python engineer."
    analyst_system_role: str = "You are a senior data scientist."


@dataclass
class AppConfig:
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    guardrails: GuardrailConfig = field(default_factory=GuardrailConfig)
    prompts: PromptConfig = field(default_factory=PromptConfig)


def _merge_dataclass(instance: Any, raw_values: dict[str, Any]) -> Any:
    for key, value in raw_values.items():
        if hasattr(instance, key):
            setattr(instance, key, value)
    return instance


def load_config(config_path: str | Path) -> AppConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    config = AppConfig()
    if "provider" in raw:
        config.provider = _merge_dataclass(config.provider, raw["provider"] or {})
    if "guardrails" in raw:
        config.guardrails = _merge_dataclass(config.guardrails, raw["guardrails"] or {})
    if "prompts" in raw:
        config.prompts = _merge_dataclass(config.prompts, raw["prompts"] or {})
    return config
