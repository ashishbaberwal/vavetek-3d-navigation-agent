"""Tools the LLM can call. The LLM supplies only choices (constraint changes, a strategy);
code computes every waypoint, number and the final status.

Dispatch rules:
  * unknown tool / bad JSON / invalid argument -> error message back to the LLM (an LLM
    mistake, not retried by us, state unchanged);
  * unexpected exception inside a tool -> the same call is retried at most 3 times;
    if it still fails the run ends with error TOOL_FAILURE.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable

from . import planner
from .feasibility import prove_infeasible, start_goal_problems
from .logs import EventLogger
from .output import build_result
from .ranking import select_distinct
from .scene import MAX_OBSTACLES, PREFERENCES, SceneError, load_obstacle_case, parse_obstacles
from .state import MAX_ATTEMPTS, MAX_TOOL_RETRIES, TaskState
from .validator import validate_route

# The schemas avoid `additionalProperties` and other advanced JSON Schema keywords: some
# OpenAI-compatible endpoints (e.g. Google AI Studio) reject them. Argument names and values
# are checked in code instead (TOOL_ARGS in dispatch, and each tool's own validation).
TOOL_SCHEMAS: list[dict] = [
    {"type": "function", "function": {
        "name": "update_constraints",
        "description": (
            "Apply ONLY the constraint changes the user's request asks for. Omit every field the "
            "request does not mention; omitted fields keep their current values. "
            "Use obstacle_case when the user names another case's obstacles, e.g. 'case B' -> 'B'."),
        "parameters": {"type": "object", "properties": {
            "preference": {"type": "string", "enum": list(PREFERENCES),
                           "description": "'shortest' or 'clearance' (greatest minimum clearance)."},
            "max_altitude": {"type": "number", "description": "Altitude cap in metres."},
            "max_distance": {"type": "number", "description": "Maximum route length in metres (> 0)."},
            "clearance": {"type": "number", "description": "Minimum obstacle clearance in metres (>= 0)."},
            "obstacle_case": {"type": "string",
                              "description": "Name of the case whose obstacles to use, e.g. 'B'."},
            "add_obstacles": {
                "type": "array",
                "description": "New axis-aligned box obstacles that appeared, added to the current set.",
                "items": {"type": "object",
                          "required": ["id", "min", "max"],
                          "properties": {
                              "id": {"type": "string"},
                              "min": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                              "max": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}}}},
            "remove_obstacles": {"type": "array", "items": {"type": "string"},
                                 "description": "Ids of obstacles that are no longer there."},
        }}}},
    {"type": "function", "function": {
        "name": "generate_routes",
        "description": (
            "Run one deterministic route generator and validate everything it returns. Uses one of "
            f"the {MAX_ATTEMPTS} planning attempts. corner_graph: fast, finds tight gaps, best for "
            "shortest routes. dense_grid: finer grid, finds other alternatives. wide_clearance: "
            "searches for routes with the greatest clearance."),
        "parameters": {"type": "object", "required": ["strategy"],
                       "properties": {"strategy": {"type": "string", "enum": list(planner.STRATEGIES)}}}}},
    {"type": "function", "function": {
        "name": "check_feasibility",
        "description": "Try to prove that no valid route can exist. Returns proven=true with a reason, or proven=false (unknown).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "finalize",
        "description": "Select, rank and report the routes. Code decides the status. Call when done.",
        "parameters": {"type": "object", "properties": {}}}},
]
TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}
TOOL_ARGS = {t["function"]["name"]: set(t["function"]["parameters"]["properties"]) for t in TOOL_SCHEMAS}
MAX_LOGGED_ARG_CHARS = 2000


class ToolArgumentError(Exception):
    """The LLM passed something invalid. Fed back to the LLM, not retried."""


@dataclass
class ToolOutcome:
    ok: bool
    payload: dict
    fatal: bool = False
    llm_mistake: bool = False
    done: bool = False          # finalize produced a result


@dataclass
class Toolbox:
    state: TaskState
    logger: EventLogger
    # Hook for tests: called before each tool body runs (can raise to simulate a failure).
    fault: Callable[[str, int], None] | None = None
    _impl: dict = field(default_factory=dict)

    def __post_init__(self):
        self._impl = {
            "update_constraints": self.update_constraints,
            "generate_routes": self.generate_routes,
            "check_feasibility": self.check_feasibility,
            "finalize": self.finalize,
        }

    # ---------------- dispatch ----------------

    def dispatch(self, name: str, raw_args: str | None) -> ToolOutcome:
        if name not in TOOL_NAMES:
            return self._mistake(name, raw_args, f"unknown tool '{name}'. Available: {sorted(TOOL_NAMES)}")
        try:
            args = json.loads(raw_args) if raw_args and raw_args.strip() else {}
        except json.JSONDecodeError as e:
            return self._mistake(name, raw_args, f"arguments are not valid JSON ({e.msg})")
        if not isinstance(args, dict):
            return self._mistake(name, raw_args, "arguments must be a JSON object")
        unknown = sorted(set(args) - TOOL_ARGS[name])
        if unknown:
            return self._mistake(name, raw_args, f"unknown argument(s) for {name}: {unknown}; "
                                                 f"allowed: {sorted(TOOL_ARGS[name])}")
        self.state.trace.append(name)
        shown = json.dumps(args)
        self.logger.event("tool_call", tool=name,
                          args=args if len(shown) <= MAX_LOGGED_ARG_CHARS else shown[:MAX_LOGGED_ARG_CHARS] + "...")
        last_exc = None
        for attempt in range(MAX_TOOL_RETRIES + 1):
            try:
                if self.fault:
                    self.fault(name, attempt)
                payload = self._impl[name](**args) if args else self._impl[name]()
            except ToolArgumentError as e:
                self.logger.event("tool_result", tool=name, ok=False, error=str(e))
                return ToolOutcome(False, {"error": str(e)}, llm_mistake=True)
            except Exception as e:  # noqa: BLE001 - any tool crash is retried
                last_exc = e
            else:
                done = name == "finalize" and self.state.result is not None
                self.logger.event("tool_result", tool=name, ok=True, result=payload)
                return ToolOutcome(True, payload, done=done)
            if attempt < MAX_TOOL_RETRIES:
                self.logger.event("tool_retry", tool=name, retry=attempt + 1,
                                  max_retries=MAX_TOOL_RETRIES,
                                  error=f"{type(last_exc).__name__}: {last_exc}")
        msg = self.logger.redact(
            f"tool {name} failed after {MAX_TOOL_RETRIES} retries: {type(last_exc).__name__}: {last_exc}")
        self.logger.event("tool_result", tool=name, ok=False, fatal=True, error=msg)
        return ToolOutcome(False, {"error": msg}, fatal=True)

    def _mistake(self, name, raw_args, msg) -> ToolOutcome:
        self.logger.event("llm_mistake", tool=name, raw_args=(raw_args or "")[:300], error=msg)
        return ToolOutcome(False, {"error": msg}, llm_mistake=True)

    # ---------------- tools ----------------

    def update_constraints(self, preference=None, max_altitude=None, max_distance=None,
                           clearance=None, obstacle_case=None, add_obstacles=None,
                           remove_obstacles=None) -> dict:
        s = self.state
        c = s.constraints
        changes: dict[str, Any] = {}

        def num(v, name):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ToolArgumentError(f"{name} must be a finite number")
            return float(v)

        if preference is not None:
            if preference not in PREFERENCES:
                raise ToolArgumentError(f"preference must be one of {PREFERENCES}")
            changes["preference"] = preference
        if max_altitude is not None:
            changes["max_altitude"] = num(max_altitude, "max_altitude")
        if max_distance is not None:
            v = num(max_distance, "max_distance")
            if v <= 0:
                raise ToolArgumentError("max_distance must be > 0")
            changes["max_distance"] = v
        if clearance is not None:
            v = num(clearance, "clearance")
            if v < 0:
                raise ToolArgumentError("clearance must be >= 0")
            changes["clearance"] = v
        if obstacle_case is not None:
            try:
                sid, obs = load_obstacle_case(s.scene_dir, obstacle_case)
            except SceneError as e:
                raise ToolArgumentError(e.message) from None
            changes["scene_id"] = sid
            changes["obstacles"] = obs
        if remove_obstacles is not None:
            if not isinstance(remove_obstacles, list) or not all(isinstance(x, str) for x in remove_obstacles):
                raise ToolArgumentError("remove_obstacles must be a list of obstacle ids")
            current = changes.get("obstacles", c.obstacles)
            missing = sorted(set(remove_obstacles) - {b.id for b in current})
            if missing:
                raise ToolArgumentError(f"no obstacle with id(s) {missing}; current: {[b.id for b in current]}")
            changes["obstacles"] = tuple(b for b in current if b.id not in set(remove_obstacles))
        if add_obstacles is not None:
            try:
                new = parse_obstacles(add_obstacles, "add_obstacles")
            except SceneError as e:
                raise ToolArgumentError(e.message) from None
            current = changes.get("obstacles", c.obstacles)
            clash = sorted({b.id for b in new} & {b.id for b in current})
            if clash:
                raise ToolArgumentError(f"obstacle id(s) {clash} already exist; use new ids")
            if len(current) + len(new) > MAX_OBSTACLES:
                raise ToolArgumentError(f"at most {MAX_OBSTACLES} obstacles are supported")
            changes["obstacles"] = tuple(current) + new
        applied = {k: v for k, v in changes.items() if getattr(c, k) != v}
        if applied:
            s.constraints = c.with_changes(**applied)
            s.proof, s.proof_checked = None, False
            kept, dropped = [], 0
            for r in s.candidates:   # revalidate routes found under the old constraints
                rep = validate_route(r.waypoints, s.constraints)
                if rep.valid:
                    r.length, r.min_clearance = rep.length, rep.min_clearance
                    kept.append(r)
                else:
                    dropped += 1
            s.candidates = kept
            shown = {k: ([b.id for b in v] if k == "obstacles" else v) for k, v in applied.items()}
            s.changes.append(shown)
            self.logger.event("decision", what="constraints_changed", changes=shown,
                              routes_kept=len(kept), routes_dropped=dropped)
        problems = start_goal_problems(s.constraints)
        out = {
            "applied": {k: ([b.id for b in v] if k == "obstacles" else v) for k, v in applied.items()},
            "unchanged_requests": sorted(set(changes) - set(applied)),
            "current_constraints": self._summary(),
            "valid_routes_kept": len(s.candidates),
        }
        if problems:
            out["warning"] = ("start or goal breaks the constraints, so no route can exist: "
                              + "; ".join(problems) + ". Call check_feasibility, then finalize.")
        return out

    def generate_routes(self, strategy=None) -> dict:
        s = self.state
        if strategy not in planner.STRATEGIES:
            raise ToolArgumentError(f"strategy must be one of {list(planner.STRATEGIES)}")
        if s.attempts >= MAX_ATTEMPTS:
            raise ToolArgumentError(f"attempt budget exhausted ({MAX_ATTEMPTS}/{MAX_ATTEMPTS}); call finalize")
        k = s.calls_per_strategy.get(strategy, 0)
        res = planner.generate(strategy, s.constraints, k, s.candidates)
        s.attempts += 1
        s.calls_per_strategy[strategy] = k + 1
        s.candidates.extend(res.routes)
        s.rejected.extend(res.rejected)
        for cand in res.candidates:
            self.logger.event("validation", attempt=s.attempts, strategy=strategy,
                              waypoints=len(cand.waypoints), valid=cand.valid,
                              failed_checks=cand.failed_checks, length_m=round(cand.length, 3),
                              min_clearance_m=round(cand.min_clearance, 3), note=cand.note.strip())
        best = select_distinct(s.candidates, s.constraints.preference)
        return {
            "attempt": f"{s.attempts}/{MAX_ATTEMPTS}",
            "attempts_left": s.attempts_left,
            "new_valid_routes": len(res.routes),
            "rejected_candidates": len(res.rejected),
            "distinct_valid_routes": len(best),
            "best_distinct": [{"length_m": round(r.length, 3),
                               "min_clearance_m": round(r.min_clearance, 3) if math.isfinite(r.min_clearance) else "unbounded"}
                              for r in best],
            "generator_info": res.info,
            "strategies_used": dict(s.calls_per_strategy),
        }

    def check_feasibility(self) -> dict:
        s = self.state
        s.proof = prove_infeasible(s.constraints)
        s.proof_checked = True
        self.logger.event("proof", proven=bool(s.proof),
                          code=s.proof.code if s.proof else None,
                          reason=s.proof.reason if s.proof else "no proof found (unknown)")
        if s.proof:
            return {"proven": True, "code": s.proof.code, "reason": s.proof.reason}
        return {"proven": False, "note": "infeasibility could not be proven; keep searching or finalize"}

    def finalize(self) -> dict:
        return finalize(self.state, self.logger, force=False)

    def _summary(self) -> dict:
        c = self.state.constraints
        return {"scene_id": c.scene_id, "preference": c.preference, "max_altitude": c.max_altitude,
                "max_distance": c.max_distance, "clearance": c.clearance,
                "obstacle_ids": [b.id for b in c.obstacles]}


# ---------------- finalize (status derived by code) ----------------

def _decide(state: TaskState, logger: EventLogger, status: str, routes, shortfall) -> dict:
    state.result = build_result(state, status, routes, shortfall)
    logger.event("decision", what="finalize", status=status, routes=len(routes),
                 attempts=state.attempts, shortfall=shortfall,
                 recommended=state.result["recommended_route_id"])
    return {"status": status, "routes": len(routes), "attempts": state.attempts,
            "explanation": state.result["explanation"]}


def spend_budget(state: TaskState, logger: EventLogger, toolbox: "Toolbox | None" = None) -> None:
    """Fallback search in code: cycle the strategies until 3 distinct routes or no budget."""
    order = list(planner.STRATEGIES)
    order = sorted(order, key=lambda s: state.calls_per_strategy.get(s, 0))
    i = 0
    tb = toolbox or Toolbox(state, logger)
    while state.attempts < MAX_ATTEMPTS:
        if len(select_distinct(state.candidates, state.constraints.preference)) >= 3:
            return
        strategy = order[i % len(order)]
        i += 1
        out = tb.dispatch("generate_routes", json.dumps({"strategy": strategy}))
        if out.fatal:
            raise RuntimeError(out.payload["error"])


def finalize(state: TaskState, logger: EventLogger, force: bool) -> dict:
    c = state.constraints
    routes = select_distinct(state.candidates, c.preference)
    if len(routes) >= 3:
        return _decide(state, logger, "ok", routes[:3], None)
    if not routes:
        if not state.proof_checked:
            state.proof = prove_infeasible(c)
            state.proof_checked = True
            logger.event("proof", proven=bool(state.proof),
                         code=state.proof.code if state.proof else None,
                         reason=state.proof.reason if state.proof else "no proof found (unknown)")
        if state.proof:
            return _decide(state, logger, "infeasible", [], {
                "kind": "proven", "code": state.proof.code, "reason": state.proof.reason})
    if state.attempts < MAX_ATTEMPTS:
        if not force and state.finalize_refusals == 0:
            state.finalize_refusals += 1
            untried = [s for s in planner.STRATEGIES if s not in state.calls_per_strategy]
            logger.event("decision", what="finalize_refused", distinct_routes=len(routes),
                         attempts_left=state.attempts_left)
            return {"refused": True,
                    "reason": (f"only {len(routes)} distinct valid route(s) and {state.attempts_left} "
                               f"attempt(s) left; a partial/not_found result needs the budget to be used"),
                    "hint": f"call generate_routes with another strategy, untried: {untried or 'none'}"}
        logger.event("guard", reason="finalize with budget left: spending remaining attempts in code",
                     attempts_left=state.attempts_left)
        state.guard_reason = state.guard_reason or "remaining attempts spent by code before finalize"
        spend_budget(state, logger)
        # Now either 3 distinct routes exist or the budget is used up, so this cannot recurse again.
        return finalize(state, logger, force=True)
    shortfall = {
        "kind": "budget_exhausted", "code": "SEARCH_BUDGET_EXHAUSTED",
        "reason": (f"Stopped after {state.attempts} of {MAX_ATTEMPTS} planning attempts with "
                   f"{len(routes)} distinct valid route(s); "
                   + ("no proof that more distinct routes cannot exist." if routes else
                      "no valid route was found and infeasibility could not be proven."))}
    return _decide(state, logger, "partial" if routes else "not_found", routes, shortfall)
