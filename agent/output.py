"""Result building (all numbers and text from code), schema check, session, atomic writes."""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Sequence

from jsonschema import Draft202012Validator

from .planner import Rejected
from .ranking import Route
from .scene import Constraints, SceneError, parse_obstacles
from .state import MAX_ATTEMPTS, TaskState
from .validator import CHECKS, validate_route

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schema" / "result.schema.json"
NO_OBSTACLE_CLEARANCE = 1000.0   # reported when the scene has no obstacles (distance is unbounded)
MAX_REJECTED_REPORTED = 10
SESSION_VERSION = 1


def _r3(x: float) -> float:
    return NO_OBSTACLE_CLEARANCE if math.isinf(x) else round(x, 3)


def _clr_text(x: float) -> str:
    return "unbounded (no obstacles)" if math.isinf(x) else f"{x:.3f} m"


def constraints_applied(c: Constraints) -> dict:
    return {
        "start": list(c.start), "goal": list(c.goal),
        "max_altitude": c.max_altitude, "max_distance": c.max_distance,
        "clearance": c.clearance, "obstacle_ids": [b.id for b in c.obstacles],
        "bounds": {"min": list(c.bounds_min), "max": list(c.bounds_max)},
    }


def _route_json(r: Route, rank_no: int) -> dict:
    return {
        "id": f"R{rank_no}", "rank": rank_no,
        "waypoints": [list(p) for p in r.waypoints],
        "length_m": round(r.length, 3),
        "min_clearance_m": _r3(r.min_clearance),
        "validation": {"status": "valid", "checks": {k: True for k in CHECKS}},
        "strategy": r.strategy,
    }


def _rejected_json(rejected: Sequence[Rejected]) -> list[dict]:
    out, seen = [], set()
    for rj in rejected:
        checks = [k for k in rj.failed_checks if k in CHECKS]
        key = tuple(map(tuple, rj.waypoints))
        if not checks or key in seen or not 2 <= len(rj.waypoints) <= 30:
            continue
        seen.add(key)
        out.append({"id": f"X{len(out) + 1}", "waypoints": [list(p) for p in rj.waypoints],
                    "failed_checks": checks})
        if len(out) == MAX_REJECTED_REPORTED:
            break
    return out


def explanation_for(status: str, routes: Sequence[Route], preference: str,
                    shortfall: dict | None, rejected_json: list[dict], n_candidates: int) -> str:
    parts = []
    if routes:
        what = "shortest" if preference == "shortest" else "route with the greatest minimum clearance"
        r1 = routes[0]
        parts.append(f"R1 is the {what} of {len(routes)} distinct valid route(s) "
                     f"(chosen from {n_candidates} validated candidate(s)): {r1.length:.3f} m long, "
                     f"minimum clearance {_clr_text(r1.min_clearance)}.")
        for i, r in enumerate(routes[1:], 2):
            parts.append(f"R{i}: {r.length:.3f} m, clearance {_clr_text(r.min_clearance)}.")
    if rejected_json:
        counts: dict[str, int] = {}
        for rj in rejected_json:
            for k in rj["failed_checks"]:
                counts[k] = counts.get(k, 0) + 1
        detail = ", ".join(f"{k} x{v}" for k, v in counts.items())
        parts.append(f"{len(rejected_json)} candidate(s) were rejected by validation ({detail}).")
    if shortfall:
        parts.append(shortfall["reason"])
    if status == "ok" and not parts:
        parts.append("3 distinct valid routes found.")
    return " ".join(parts)


def build_result(state: TaskState, status: str, routes: Sequence[Route],
                 shortfall: dict | None) -> dict:
    c = state.constraints
    rej = _rejected_json(state.rejected)
    res = {
        "schema_version": "1.0",
        "scene_id": c.scene_id,
        "request": state.request,
        "status": status,
        "preference": c.preference,
        "constraints_applied": constraints_applied(c),
        "routes": [_route_json(r, i) for i, r in enumerate(routes, 1)],
        "recommended_route_id": "R1" if routes else None,
        "rejected_routes": rej,
        "attempts": state.attempts,
        "max_attempts": MAX_ATTEMPTS,
        "explanation": explanation_for(status, routes, c.preference, shortfall, rej,
                                       len(state.candidates)),
        "attempts_by_strategy": dict(state.calls_per_strategy),
        "trace": list(state.trace),
    }
    if shortfall:
        res["shortfall"] = shortfall
    if state.guard_reason:
        res["guard"] = state.guard_reason
    return res


def build_error_result(request: str, scene_id: str | None, code: str, message: str,
                       state: TaskState | None = None) -> dict:
    res = {
        "schema_version": "1.0",
        "scene_id": scene_id or "unknown",
        "request": request,
        "status": "error",
        "preference": state.constraints.preference if state else None,
        "constraints_applied": constraints_applied(state.constraints) if state else None,
        "routes": [],
        "recommended_route_id": None,
        "attempts": state.attempts if state else 0,
        "max_attempts": MAX_ATTEMPTS,
        "error": {"code": code, "message": message},
        "explanation": f"No route reported: {message}",
    }
    if state:
        res["trace"] = list(state.trace)
    return res


_validator: Draft202012Validator | None = None


def check_schema(result: dict, schema_path: Path = SCHEMA_PATH) -> list[str]:
    global _validator
    if _validator is None or schema_path != SCHEMA_PATH:
        _validator = Draft202012Validator(json.loads(Path(schema_path).read_text()))
    return [f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}"
            for e in _validator.iter_errors(result)]


def write_json_atomic(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ---------------- session ----------------

def load_session(path: Path) -> dict | None:
    from .scene import read_json
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = read_json(path)
    except SceneError as e:
        raise SceneError(f"session file: {e.message}") from None
    if not isinstance(data, dict) or data.get("version") != SESSION_VERSION or "constraints" not in data:
        raise SceneError(f"session file {path.name} has an unknown format")
    return data


def constraints_from_session(data: dict) -> Constraints:
    from .scene import parse_scene
    d = data["constraints"]
    if not isinstance(d, dict):
        raise SceneError("session constraints must be an object")
    scene_like = {
        "id": d.get("scene_id"), "bounds": d.get("bounds"), "start": d.get("start"),
        "goal": d.get("goal"), "max_altitude": d.get("max_altitude"),
        "max_distance": d.get("max_distance"), "clearance": d.get("clearance"),
        "obstacles": d.get("obstacles"), "preference": d.get("preference"),
    }
    try:
        return parse_scene(scene_like)
    except SceneError as e:
        raise SceneError(f"session constraints are invalid: {e.message}") from None


def session_routes(data: dict, c: Constraints) -> tuple[list[Route], list[Rejected]]:
    """Revalidate routes kept from earlier requests against the current constraints."""
    valid, rejected = [], []
    routes = data.get("routes", [])
    for wps in (routes if isinstance(routes, list) else [])[:40]:
        try:
            pts = [tuple(float(v) for v in p) for p in wps]
        except (TypeError, ValueError):
            continue
        rep = validate_route(pts, c)
        if rep.valid:
            valid.append(Route(pts, rep.length, rep.min_clearance, "session"))
        elif rep.failed_checks:
            rejected.append(Rejected(pts, rep.failed_checks, rep.structural_errors, "session"))
    return valid, rejected


def save_session(path: Path, base_scene: Path, state: TaskState, result: dict, out: Path) -> None:
    path = Path(path)
    old = load_session(path) if path.exists() else None
    history = (old or {}).get("history", []) if old and old.get("base_scene") == str(base_scene) else []
    history.append({"request": state.request, "status": result["status"], "out": str(out)})
    data = {
        "version": SESSION_VERSION,
        "base_scene": str(base_scene),
        "constraints": state.constraints.to_dict(),
        "routes": [[list(p) for p in r.waypoints] for r in state.candidates[:40]],
        "history": history,
    }
    write_json_atomic(path, data)


__all__ = [
    "build_result", "build_error_result", "check_schema", "write_json_atomic",
    "load_session", "constraints_from_session", "session_routes", "save_session",
    "parse_obstacles",
]
