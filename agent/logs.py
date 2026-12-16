"""JSON-lines event log: one object per line, flushed immediately, secrets redacted."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def _jsonable(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


class EventLogger:
    def __init__(self, path: Path | None, run_id: str, secrets: Iterable[str] = ()):
        self.path = Path(path) if path else None
        self.run_id = run_id
        self.secrets = [s for s in secrets if s and len(s) >= 4]
        self.events: list[dict] = []          # kept in memory too (tests, result trace)
        self.write_error: str | None = None
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                self._disable(e)

    def add_secret(self, secret: str) -> None:
        if secret and len(secret) >= 4 and secret not in self.secrets:
            self.secrets.append(secret)

    def redact(self, text: str) -> str:
        for s in self.secrets:
            text = text.replace(s, "***")
        return text

    def event(self, kind: str, **fields: Any) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "run_id": self.run_id, "event": kind, **_jsonable(fields)}
        line = self.redact(json.dumps(rec, ensure_ascii=False))
        self.events.append(json.loads(line))
        if self.path:
            try:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError as e:
                self._disable(e)

    def _disable(self, e: OSError) -> None:
        """A log problem must never stop a result being written: keep logging in memory."""
        self.write_error = f"{type(e).__name__}: {e.strerror or e}"
        print(f"warning: cannot write log {self.path} ({self.write_error}); continuing without a log file",
              file=sys.stderr)
        self.path = None

    def of(self, kind: str) -> list[dict]:
        return [e for e in self.events if e["event"] == kind]
