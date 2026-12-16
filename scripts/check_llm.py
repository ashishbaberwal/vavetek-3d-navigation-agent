"""Confirm the configured model supports tool calling.

    python scripts/check_llm.py

Sends one message with one dummy tool (`ping`) and checks that a tool call comes back.
Exit 0 = tool calling works, 2 = model replied without a tool call, 1 = API/config error.
The API key is never printed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.config import ConfigError, load_config  # noqa: E402
from agent.llm import LLMError, OpenAICompatibleClient  # noqa: E402
from agent.logs import EventLogger  # noqa: E402

PING_TOOL = {
    "type": "function",
    "function": {
        "name": "ping",
        "description": "Echo a short message back. Always call this tool.",
        "parameters": {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
            "additionalProperties": False,
        },
    },
}


def main() -> int:
    try:
        cfg = load_config()
    except ConfigError as e:
        print(f"config error: {e}")
        return 1
    m = cfg.masked()
    print(f"provider={m['provider']} host={m['base_url_host']} model={m['model']} key={m['api_key']}")
    logger = EventLogger(None, "check_llm", [cfg.api_key])
    client = OpenAICompatibleClient(cfg, logger)
    messages = [
        {"role": "system", "content": "You are a tool-calling test. Respond only by calling a tool."},
        {"role": "user", "content": "Call the ping tool with message 'hello'."},
    ]
    try:
        reply = client.chat(messages, [PING_TOOL])
    except LLMError as e:
        print(f"FAIL: {e.message}")
        return 1
    calls = [t for t in reply.tool_calls if t.name == "ping"]
    if not calls:
        print(f"FAIL: the model replied without a ping tool call (text: {(reply.content or '')[:120]!r}).")
        print("      Choose a model that supports OpenAI-style tool calling.")
        return 2
    try:
        args = json.loads(calls[0].arguments or "{}")
    except json.JSONDecodeError:
        print(f"FAIL: ping was called but its arguments are not valid JSON: {calls[0].arguments!r}")
        return 2
    print(f"OK: tool call received: ping({json.dumps(args)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
