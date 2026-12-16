"""LLM settings from the environment (.env). The provider is chosen by config only.

LLM_PROVIDER=openai_compatible | ollama
LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, LLM_TIMEOUT_SECONDS

Both providers use the same OpenAI-compatible client; Ollama serves /v1 locally.
The key is never printed: LLMConfig hides it from repr and masked() shows '***'.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

PROVIDERS = ("openai_compatible", "ollama")
OLLAMA_DEFAULT_URL = "http://localhost:11434/v1"
OLLAMA_PLACEHOLDER_KEY = "ollama"


class ConfigError(Exception):
    """Missing or invalid LLM setting. Messages name the variable, never its value."""


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    base_url: str
    model: str
    timeout: float = 60.0
    api_key: str = field(default="", repr=False)

    def masked(self) -> dict:
        return {
            "provider": self.provider,
            "base_url_host": urlparse(self.base_url).netloc or self.base_url,
            "model": self.model,
            "timeout": self.timeout,
            "api_key": "***" if self.api_key else "(empty)",
        }


def _clean(value: str | None) -> str:
    # Allow inline comments such as `LLM_PROVIDER=ollama   # local`.
    if value is None:
        return ""
    v = value.split(" #", 1)[0].strip()
    return v.strip('"').strip("'")


def load_config(env: Mapping[str, str] | None = None, dotenv_path: Path | None = None) -> LLMConfig:
    if env is None:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path or Path(__file__).resolve().parents[1] / ".env", override=False)
        env = os.environ
    provider = _clean(env.get("LLM_PROVIDER")) or "openai_compatible"
    if provider not in PROVIDERS:
        raise ConfigError(f"LLM_PROVIDER must be one of {', '.join(PROVIDERS)}")
    base_url = _clean(env.get("LLM_BASE_URL"))
    api_key = _clean(env.get("LLM_API_KEY"))
    model = _clean(env.get("LLM_MODEL"))
    if provider == "ollama":
        base_url = base_url or OLLAMA_DEFAULT_URL
        api_key = api_key or OLLAMA_PLACEHOLDER_KEY
    else:
        if not base_url:
            raise ConfigError("LLM_BASE_URL is not set")
        if not api_key:
            raise ConfigError("LLM_API_KEY is not set")
    if not model:
        raise ConfigError("LLM_MODEL is not set")
    if urlparse(base_url).scheme not in ("http", "https"):
        raise ConfigError("LLM_BASE_URL must start with http:// or https://")
    raw_timeout = _clean(env.get("LLM_TIMEOUT_SECONDS")) or "60"
    try:
        timeout = float(raw_timeout)
        if timeout <= 0:
            raise ValueError
    except ValueError:
        raise ConfigError("LLM_TIMEOUT_SECONDS must be a positive number") from None
    return LLMConfig(provider, base_url.rstrip("/"), model, timeout, api_key)
