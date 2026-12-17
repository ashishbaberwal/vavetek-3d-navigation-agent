"""LLM config and client: retries, non-retryable errors, response parsing. No network."""
from types import SimpleNamespace

import openai
import pytest

from agent.config import ConfigError, load_config
from agent.llm import LLMError, OpenAICompatibleClient, parse_response
from agent.logs import EventLogger

KEY = "sk-test-SECRET-123456"


def fake_exc(cls, msg="boom", status=None):
    """Build an openai exception without touching its HTTP library (works on any SDK version)."""
    exc = cls.__new__(cls)
    Exception.__init__(exc, msg)
    exc.message = msg
    if status is not None:
        exc.status_code = status
        exc.response = SimpleNamespace(headers={}, status_code=status)
    return exc


def cfg(**over):
    env = {"LLM_PROVIDER": "openai_compatible", "LLM_BASE_URL": "https://example.invalid/v1",
           "LLM_API_KEY": KEY, "LLM_MODEL": "m", **over}
    return load_config(env)


# ---------------- config ----------------

def test_config_masks_key():
    c = cfg()
    assert KEY not in repr(c) and c.masked()["api_key"] == "***"
    assert c.masked()["base_url_host"] == "example.invalid"


def test_ollama_defaults_and_inline_comment():
    c = load_config({"LLM_PROVIDER": "ollama   # local", "OLLAMA_MODEL": "qwen2.5:7b"})
    assert c.base_url == "http://localhost:11434/v1" and c.api_key == "ollama"
    assert c.secret == ""        # the placeholder is not redacted from logs


def test_provider_switch_is_one_setting():
    """Both blocks in .env (as in .env.example); flipping LLM_PROVIDER alone switches."""
    env = {"LLM_BASE_URL": "https://tokenharbor.ai/v1", "LLM_API_KEY": KEY, "LLM_MODEL": "remote-m",
           "OLLAMA_BASE_URL": "http://localhost:11434/v1", "OLLAMA_MODEL": "qwen2.5:7b"}
    remote = load_config({**env, "LLM_PROVIDER": "openai_compatible"})
    local = load_config({**env, "LLM_PROVIDER": "ollama"})
    assert (remote.base_url, remote.model, remote.api_key) == ("https://tokenharbor.ai/v1", "remote-m", KEY)
    assert (local.base_url, local.model) == ("http://localhost:11434/v1", "qwen2.5:7b")
    assert local.api_key != KEY             # the remote key is never sent to Ollama


def test_env_example_switches_with_one_line():
    from dotenv import dotenv_values
    from conftest import ROOT
    env = {k: v or "" for k, v in dotenv_values(ROOT / ".env.example").items()}
    env["LLM_API_KEY"], env["LLM_MODEL"] = KEY, "m"
    assert load_config(env).provider == "openai_compatible"
    local = load_config({**env, "LLM_PROVIDER": "ollama"})
    assert local.base_url.startswith("http://localhost:11434") and local.api_key != KEY


def test_url_credentials_rejected_and_not_logged():
    with pytest.raises(ConfigError, match="username or password"):
        cfg(LLM_BASE_URL="https://user:pw@example.invalid/v1")
    assert cfg(LLM_BASE_URL="https://example.invalid:8443/v1").masked()["base_url_host"] == "example.invalid:8443"


@pytest.mark.parametrize("over, var", [
    ({"LLM_API_KEY": ""}, "LLM_API_KEY"), ({"LLM_MODEL": ""}, "LLM_MODEL"),
    ({"LLM_BASE_URL": ""}, "LLM_BASE_URL"), ({"LLM_PROVIDER": "acme"}, "LLM_PROVIDER"),
    ({"LLM_TIMEOUT_SECONDS": "-1"}, "LLM_TIMEOUT_SECONDS"),
    ({"LLM_PROVIDER": "ollama"}, "OLLAMA_MODEL"),
    ({"LLM_BASE_URL": "ftp://example.invalid"}, "LLM_BASE_URL"),
])
def test_config_errors_name_the_variable(over, var):
    with pytest.raises(ConfigError, match=var) as e:
        cfg(**over)
    assert KEY not in str(e.value)


# ---------------- client retries ----------------

def ok_response(name="finalize", args="{}"):
    tc = SimpleNamespace(id="c1", function=SimpleNamespace(name=name, arguments=args))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tc]))])


class FakeOpenAI:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def status_error(cls, code, msg="boom"):
    return fake_exc(cls, msg, code)


def make(script):
    sleeps = []
    logger = EventLogger(None, "t")
    fake = FakeOpenAI(script)
    client = OpenAICompatibleClient(cfg(), logger, sleep=sleeps.append, client=fake)
    return client, fake, sleeps, logger


def test_timeout_then_success_retries():
    client, fake, sleeps, logger = make([fake_exc(openai.APITimeoutError, 'timed out'),
                                         status_error(openai.RateLimitError, 429),
                                         status_error(openai.InternalServerError, 503),
                                         ok_response()])
    reply = client.chat([], [])
    assert reply.tool_calls[0].name == "finalize"
    assert fake.calls == 4 and len(sleeps) == 3
    assert [round(s) for s in sleeps] == [1, 2, 4]          # exponential backoff
    assert len(logger.of("llm_retry")) == 3


def test_gives_up_after_three_retries():
    client, fake, sleeps, _ = make([fake_exc(openai.APITimeoutError, 'timed out')] * 4)
    with pytest.raises(LLMError, match="after 3 retries"):
        client.chat([], [])
    assert fake.calls == 4


@pytest.mark.parametrize("cls, code", [
    (openai.AuthenticationError, 401), (openai.NotFoundError, 404),
    (openai.BadRequestError, 400), (openai.PermissionDeniedError, 403),
])
def test_bad_key_or_unknown_model_not_retried(cls, code):
    client, fake, sleeps, logger = make([status_error(cls, code, f"bad {KEY}")])
    with pytest.raises(LLMError, match="not retried") as e:
        client.chat([], [])
    assert fake.calls == 1 and sleeps == [] and e.value.status == code
    assert KEY not in str(logger.events)                    # key redacted from the log


def test_parse_response_quirks():
    assert parse_response(SimpleNamespace(choices=[])).tool_calls == []
    r = parse_response(ok_response("generate_routes", {"strategy": "dense_grid"}))  # dict args
    assert r.tool_calls[0].arguments == '{"strategy": "dense_grid"}'


def test_tool_schemas_use_only_portable_keywords():
    """Some OpenAI-compatible endpoints (e.g. Google AI Studio) reject advanced JSON Schema
    keywords such as additionalProperties; keep the tool schemas to the common subset."""
    from agent.tools import TOOL_SCHEMAS
    banned = {"additionalProperties", "$ref", "oneOf", "anyOf", "allOf", "const", "pattern"}

    def keys(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k
                yield from keys(v)
        elif isinstance(node, list):
            for v in node:
                yield from keys(v)
    assert not banned & set(keys(TOOL_SCHEMAS))
