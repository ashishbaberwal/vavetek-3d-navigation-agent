"""Scene loading and input validation.

A scene file has the keys: id, bounds{min,max}, start, goal, max_altitude,
max_distance, clearance, obstacles[{id,min,max}], preference.
Every problem raises SceneError with a message naming the field.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

Vec3 = tuple[float, float, float]
EPS = 1e-6
PREFERENCES = ("shortest", "clearance")
MAX_FILE_BYTES = 5_000_000      # scene/session files larger than this are rejected
MAX_OBSTACLES = 200             # keeps planning time and memory bounded
MAX_COORD = 1e6                 # |coordinate| limit in metres
REQUIRED_KEYS = (
    "id", "bounds", "start", "goal", "max_altitude",
    "max_distance", "clearance", "obstacles", "preference",
)


class SceneError(Exception):
    """Malformed scene or obstacle file. Maps to error code MALFORMED_INPUT."""

    code = "MALFORMED_INPUT"

    def __init__(self, message: str, scene_id: str | None = None):
        super().__init__(message)
        self.message = message
        self.scene_id = scene_id


@dataclass(frozen=True)
class Box:
    id: str
    min: Vec3
    max: Vec3


@dataclass(frozen=True)
class Constraints:
    scene_id: str
    bounds_min: Vec3
    bounds_max: Vec3
    start: Vec3
    goal: Vec3
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: tuple[Box, ...]
    preference: str

    def with_changes(self, **changes: Any) -> "Constraints":
        return replace(self, **changes)

    def to_dict(self) -> dict:
        return {
            "scene_id": self.scene_id,
            "bounds": {"min": list(self.bounds_min), "max": list(self.bounds_max)},
            "start": list(self.start),
            "goal": list(self.goal),
            "max_altitude": self.max_altitude,
            "max_distance": self.max_distance,
            "clearance": self.clearance,
            "obstacles": [
                {"id": b.id, "min": list(b.min), "max": list(b.max)} for b in self.obstacles
            ],
            "preference": self.preference,
        }


def _number(value: Any, field: str) -> float:
    # bool is a subclass of int in Python; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SceneError(f"'{field}' must be a number, got {type(value).__name__}")
    try:
        v = float(value)
    except OverflowError:
        raise SceneError(f"'{field}' is too large") from None
    if not math.isfinite(v):
        raise SceneError(f"'{field}' must be finite")
    if abs(v) > MAX_COORD:
        raise SceneError(f"'{field}' must be within +/-{MAX_COORD:g} m")
    return v


def _point(value: Any, field: str) -> Vec3:
    if not isinstance(value, list) or len(value) != 3:
        raise SceneError(f"'{field}' must be a list of 3 numbers")
    x, y, z = (_number(v, f"{field}[{i}]") for i, v in enumerate(value))
    return (x, y, z)


def _min_max(obj: Any, field: str) -> tuple[Vec3, Vec3]:
    if not isinstance(obj, dict):
        raise SceneError(f"'{field}' must be an object with 'min' and 'max'")
    for k in ("min", "max"):
        if k not in obj:
            raise SceneError(f"'{field}' is missing '{k}'")
    lo = _point(obj["min"], f"{field}.min")
    hi = _point(obj["max"], f"{field}.max")
    for axis, (a, b) in zip("xyz", zip(lo, hi)):
        if a > b:
            raise SceneError(f"'{field}': min.{axis}={a} is greater than max.{axis}={b}")
    return lo, hi


def parse_obstacles(raw: Any, field: str = "obstacles") -> tuple[Box, ...]:
    if not isinstance(raw, list):
        raise SceneError(f"'{field}' must be a list")
    if len(raw) > MAX_OBSTACLES:
        raise SceneError(f"'{field}' has {len(raw)} obstacles; at most {MAX_OBSTACLES} are supported")
    boxes: list[Box] = []
    seen: set[str] = set()
    for i, ob in enumerate(raw):
        name = f"{field}[{i}]"
        if not isinstance(ob, dict):
            raise SceneError(f"'{name}' must be an object")
        oid = ob.get("id")
        if not isinstance(oid, str) or not oid:
            raise SceneError(f"'{name}.id' must be a non-empty string")
        if oid in seen:
            raise SceneError(f"duplicate obstacle id '{oid}'")
        seen.add(oid)
        lo, hi = _min_max(ob, name)
        boxes.append(Box(oid, lo, hi))
    return tuple(boxes)


def parse_scene(data: Any) -> Constraints:
    if not isinstance(data, dict):
        raise SceneError("scene must be a JSON object")
    scene_id = data.get("id") if isinstance(data.get("id"), str) else None
    try:
        missing = [k for k in REQUIRED_KEYS if k not in data]
        if missing:
            raise SceneError(f"missing required key(s): {', '.join(missing)}")
        if not isinstance(data["id"], str) or not data["id"]:
            raise SceneError("'id' must be a non-empty string")
        bmin, bmax = _min_max(data["bounds"], "bounds")
        max_distance = _number(data["max_distance"], "max_distance")
        if max_distance <= 0:
            raise SceneError("'max_distance' must be greater than 0")
        clearance = _number(data["clearance"], "clearance")
        if clearance < 0:
            raise SceneError("'clearance' must be 0 or greater")
        pref = data["preference"]
        if pref not in PREFERENCES:
            raise SceneError(f"'preference' must be one of {PREFERENCES}, got {pref!r}")
        return Constraints(
            scene_id=data["id"],
            bounds_min=bmin,
            bounds_max=bmax,
            start=_point(data["start"], "start"),
            goal=_point(data["goal"], "goal"),
            max_altitude=_number(data["max_altitude"], "max_altitude"),
            max_distance=max_distance,
            clearance=clearance,
            obstacles=parse_obstacles(data["obstacles"]),
            preference=pref,
        )
    except SceneError as e:
        e.scene_id = scene_id
        raise


def read_json(path: Path) -> Any:
    path = Path(path)
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise SceneError(f"{path.name} is larger than {MAX_FILE_BYTES // 1_000_000} MB")
        text = path.read_text(encoding="utf-8-sig")   # tolerate a BOM from Windows editors
    except FileNotFoundError:
        raise SceneError(f"file not found: {path.name}") from None
    except UnicodeDecodeError:
        raise SceneError(f"{path.name} is not UTF-8 text") from None
    except OSError as e:
        raise SceneError(f"cannot read {path.name}: {e.strerror}") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise SceneError(f"invalid JSON in {path.name}: {e.msg} (line {e.lineno})") from None
    except (RecursionError, ValueError) as e:   # deeply nested JSON, huge integer literals
        raise SceneError(f"invalid JSON in {path.name}: {type(e).__name__}") from None


def load_scene(path: Path) -> Constraints:
    try:
        return parse_scene(read_json(path))
    except SceneError as e:
        if e.scene_id is None:
            e.scene_id = Path(path).stem
        raise


_CASE_RE = re.compile(r"^\s*(?:case[\s_-]*)?([A-Za-z0-9]+)\s*$", re.IGNORECASE)


def resolve_case_path(scene_dir: Path, case: str) -> Path:
    """'B', 'b', 'case b', 'case_b', 'case_b.json' -> <scene_dir>/case_b.json."""
    if not isinstance(case, str):
        raise SceneError("obstacle_case must be a string")
    name = case.strip()
    if name.lower().endswith(".json"):
        name = name[:-5]
    m = _CASE_RE.match(name)
    if not m:
        raise SceneError(f"cannot interpret obstacle case {case!r}")
    return Path(scene_dir) / f"case_{m.group(1).lower()}.json"


def load_obstacle_case(scene_dir: Path, case: str) -> tuple[str, tuple[Box, ...]]:
    """Return (scene id, obstacles) from the named case file. Nothing else is taken."""
    path = resolve_case_path(scene_dir, case)
    data = read_json(path)
    if not isinstance(data, dict):
        raise SceneError(f"{path.name} must be a JSON object")
    if "obstacles" not in data:
        raise SceneError(f"{path.name} has no 'obstacles'")
    sid = data.get("id")
    if not isinstance(sid, str) or not sid:
        sid = path.stem
    return sid, parse_obstacles(data["obstacles"], f"{path.name}.obstacles")


def allowed_box(c: Constraints) -> tuple[Vec3, Vec3]:
    """The allowed space: bounds with z capped at max_altitude. It is a box."""
    top = min(c.bounds_max[2], c.max_altitude)
    return c.bounds_min, (c.bounds_max[0], c.bounds_max[1], top)
