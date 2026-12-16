"""LLM settings from the environment (.env). The provider is chosen by ONE setting.

LLM_PROVIDER=openai_compatible | ollama   <- the only line to change when switching
openai_compatible: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
ollama:            OLLAMA_BASE_URL (default http://localhost:11434/v1), OLLAMA_MODEL
both:              LLM_TIMEOUT_SECONDS (default 60)

Each provider has its own variables, so both blocks can sit in .env at once and the
Ollama setting never sends the remote key anywhere. Both providers use the same
OpenAI-compatible client; Ollama serves /v1 locally.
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

    @property
    def secret(self) -> str:
        """The value to redact from logs ('' for the Ollama placeholder, which is not secret)."""
        return "" if self.provider == "ollama" else self.api_key

    def masked(self) -> dict:
        u = urlparse(self.base_url)
        host = (u.hostname or "") + (f":{u.port}" if u.port else "")   # never user:pass@
        return {
            "provider": self.provider,
            "base_url_host": host or "(unparsed)",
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
    if provider == "ollama":
        url_var, model_var = "OLLAMA_BASE_URL", "OLLAMA_MODEL"
        base_url = _clean(env.get(url_var)) or OLLAMA_DEFAULT_URL
        model = _clean(env.get(model_var))
        api_key = OLLAMA_PLACEHOLDER_KEY        # Ollama ignores it; the remote key is never used
    else:
        url_var, model_var = "LLM_BASE_URL", "LLM_MODEL"
        base_url = _clean(env.get(url_var))
        model = _clean(env.get(model_var))
        api_key = _clean(env.get("LLM_API_KEY"))
        if not base_url:
            raise ConfigError("LLM_BASE_URL is not set")
        if not api_key:
            raise ConfigError("LLM_API_KEY is not set")
    if not model:
        raise ConfigError(f"{model_var} is not set")
    u = urlparse(base_url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ConfigError(f"{url_var} must be an http:// or https:// URL")
    if u.username or u.password:
        raise ConfigError(f"{url_var} must not contain a username or password")
    raw_timeout = _clean(env.get("LLM_TIMEOUT_SECONDS")) or "60"
    try:
        timeout = float(raw_timeout)
        if timeout <= 0:
            raise ValueError
    except ValueError:
        raise ConfigError("LLM_TIMEOUT_SECONDS must be a positive number") from None
    return LLMConfig(provider, base_url.rstrip("/"), model, timeout, api_key)
