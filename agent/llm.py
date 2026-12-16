"""One LLM client for every OpenAI-compatible endpoint (Token Harbor, OpenAI, Ollama /v1).

Retries: timeouts, connection errors, 408/409/429 and 5xx are retried at most 3 times
(4 tries in total) with exponential backoff 1 s, 2 s, 4 s (+ jitter, honouring Retry-After
up to 10 s). Bad key (401), forbidden (403), unknown model (404) and bad requests (400/422)
are not retried. The SDK's own retries are disabled so the count is ours.
"""
from __future__ import annotations

import json
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

from .config import LLMConfig
from .logs import EventLogger

MAX_RETRIES = 3
BACKOFF = (1.0, 2.0, 4.0)
RETRYABLE_STATUS = {408, 409, 429}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str           # raw JSON string as produced by the model


@dataclass
class LLMReply:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    def as_message(self) -> dict:
        msg: dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": t.id, "type": "function",
                 "function": {"name": t.name, "arguments": t.arguments}}
                for t in self.tool_calls
            ]
        return msg


class LLMError(Exception):
    def __init__(self, message: str, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.message = message
        self.retryable = retryable
        self.status = status


class LLMClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply: ...


def classify(exc: Exception) -> tuple[bool, int | None, str]:
    """(retryable, http status, short label) for an exception from the openai SDK."""
    import openai

    if isinstance(exc, openai.APITimeoutError):
        return True, None, "timeout"
    if isinstance(exc, openai.APIConnectionError):
        return True, None, "connection_error"
    if isinstance(exc, openai.APIStatusError):
        st = exc.status_code
        if st in RETRYABLE_STATUS or st >= 500:
            return True, st, "rate_limited" if st == 429 else "server_error"
        labels = {400: "bad_request", 401: "authentication_failed", 402: "payment_required",
                  403: "permission_denied",
                  404: "not_found (unknown model or wrong base URL)", 422: "unprocessable"}
        return False, st, labels.get(st, "client_error")
    return False, None, type(exc).__name__


def _retry_after(exc: Exception) -> float | None:
    try:
        v = exc.response.headers.get("retry-after")  # type: ignore[attr-defined]
        return min(float(v), 10.0) if v is not None else None
    except Exception:
        return None


def parse_response(resp) -> LLMReply:
    """Turn an OpenAI chat completion into LLMReply, tolerating provider quirks.

    A body that is not a chat completion at all (HTML page, JSON list, no `choices`
    field, null message) means the endpoint is wrong: raise instead of treating it as
    an empty reply, so a misconfiguration is reported as LLM_FAILURE and not hidden by
    the guard. An empty `choices` list is kept as a no-tool-call reply (content filters)."""
    if isinstance(resp, (str, bytes, list, dict)) or not hasattr(resp, "choices"):
        raise LLMError("unexpected response from the endpoint: not a chat completion "
                       "(check LLM_BASE_URL, it usually ends in /v1)", retryable=False)
    choices = resp.choices
    if choices is None:
        raise LLMError("unexpected response from the endpoint: 'choices' is null", retryable=False)
    if not choices:
        return LLMReply(None, [])
    msg = getattr(choices[0], "message", None)
    if msg is None:
        raise LLMError("unexpected response from the endpoint: the reply has no message", retryable=False)
    calls = []
    for tc in getattr(msg, "tool_calls", None) or []:
        fn = getattr(tc, "function", None)
        if fn is None:
            continue
        args = fn.arguments
        if isinstance(args, (dict, list)):          # some servers send parsed JSON
            args = json.dumps(args)
        calls.append(ToolCall(getattr(tc, "id", None) or f"call_{uuid.uuid4().hex[:8]}",
                              (fn.name or "").strip(), args if isinstance(args, str) else ""))
    return LLMReply(getattr(msg, "content", None), calls)


class OpenAICompatibleClient:
    def __init__(self, cfg: LLMConfig, logger: EventLogger,
                 sleep: Callable[[float], None] = time.sleep, client=None):
        self.cfg = cfg
        self.logger = logger
        self.sleep = sleep
        logger.add_secret(cfg.secret)
        if client is None:
            import openai
            client = openai.OpenAI(base_url=cfg.base_url, api_key=cfg.api_key,
                                   timeout=cfg.timeout, max_retries=0)
        self.client = client

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        for attempt in range(MAX_RETRIES + 1):
            t0 = time.monotonic()
            try:
                resp = self.client.chat.completions.create(
                    model=self.cfg.model, messages=messages, tools=tools,
                    tool_choice="auto", temperature=0)
            except Exception as exc:  # noqa: BLE001 - classified below
                retryable, status, label = classify(exc)
                fields = dict(model=self.cfg.model, attempt=attempt + 1, status=status,
                              error=label, detail=self.logger.redact(str(exc))[:300],
                              latency_s=round(time.monotonic() - t0, 3))
                if retryable and attempt < MAX_RETRIES:
                    wait = _retry_after(exc) or BACKOFF[attempt] + random.uniform(0, 0.25)
                    self.logger.event("llm_retry", wait_s=round(wait, 2), **fields)
                    self.sleep(wait)
                    continue
                self.logger.event("llm_error", retries_used=attempt, **fields)
                why = "after 3 retries" if retryable else "not retried"
                raise LLMError(f"LLM call failed ({label}{f', HTTP {status}' if status else ''}, {why})",
                               retryable, status) from None
            try:
                reply = parse_response(resp)
            except LLMError as e:
                self.logger.event("llm_error", model=self.cfg.model, attempt=attempt + 1,
                                  error="bad_response", detail=e.message)
                raise
            self.logger.event("llm_call", model=self.cfg.model, attempt=attempt + 1,
                              latency_s=round(time.monotonic() - t0, 3),
                              tool_calls=[t.name for t in reply.tool_calls],
                              content=(reply.content or "")[:200])
            return reply
        raise LLMError("unreachable")  # pragma: no cover


class StubLLM:
    """Offline stand-in. Replays a script of LLMReply objects, exceptions, or callables
    that receive the message list and return a reply (for adaptive tests)."""

    def __init__(self, script: Sequence, logger: EventLogger | None = None, repeat_last: bool = False):
        self.script = list(script)
        self.logger = logger
        self.repeat_last = repeat_last
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        self.calls.append([dict(m) for m in messages])
        if not self.script:
            raise LLMError("stub script exhausted", retryable=False)
        item = self.script[0] if (self.repeat_last and len(self.script) == 1) else self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        reply = item(messages) if callable(item) else item
        if self.logger:
            self.logger.event("llm_call", model="stub", tool_calls=[t.name for t in reply.tool_calls])
        return reply


def call(name: str, **args) -> ToolCall:
    """Helper for scripts and tests: build a ToolCall with JSON arguments."""
    return ToolCall(f"call_{uuid.uuid4().hex[:8]}", name, json.dumps(args))


def reply(*calls: ToolCall, content: str | None = None) -> LLMReply:
    return LLMReply(content, list(calls))
