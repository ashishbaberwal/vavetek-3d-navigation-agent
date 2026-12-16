"""Task state for one request. Constraints persist across requests via the session file."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .feasibility import Proof
from .planner import Rejected
from .ranking import Route
from .scene import Constraints

MAX_ATTEMPTS = 12
MAX_TOOL_RETRIES = 3


@dataclass
class TaskState:
    request: str
    constraints: Constraints
    scene_dir: Path
    attempts: int = 0
    calls_per_strategy: dict[str, int] = field(default_factory=dict)
    candidates: list[Route] = field(default_factory=list)   # valid under current constraints
    rejected: list[Rejected] = field(default_factory=list)
    proof: Proof | None = None
    proof_checked: bool = False
    finalize_refusals: int = 0
    changes: list[dict] = field(default_factory=list)       # constraint changes applied
    trace: list[str] = field(default_factory=list)          # tool names in call order
    guard_reason: str | None = None
    result: dict | None = None

    @property
    def attempts_left(self) -> int:
        return MAX_ATTEMPTS - self.attempts
