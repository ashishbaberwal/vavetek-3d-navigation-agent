"""The LLM tool-calling loop with guards.

Each turn: send messages + tool schemas -> the LLM returns tool calls -> dispatch them ->
append the tool results -> repeat until finalize produces a result.

Guards (all logged as `guard` events):
  * 3 consecutive turns with no usable tool call (text only, unknown tool, bad JSON)
  * MAX_TURNS turns without a result
In both cases code finishes the plan itself (fallback strategies, then finalize).
If the LLM transport keeps failing (LLMError after retries), the run ends with
error LLM_FAILURE. If a tool keeps crashing after 3 retries: error TOOL_FAILURE.
"""
from __future__ import annotations

import json

from .llm import LLMClient, LLMError
from .logs import EventLogger
from .output import build_error_result
from .tools import TOOL_SCHEMAS, Toolbox, finalize, spend_budget
from .state import MAX_ATTEMPTS, TaskState

MAX_TURNS = 20
MAX_CONSECUTIVE_MISTAKES = 3

SYSTEM_PROMPT = f"""You are the planning agent of a 3D drone route planner. You never compute
routes, distances or statuses yourself: deterministic tools do that. Your job is to choose tools.

Procedure:
1. Read the user's request. If it changes any constraint, call update_constraints ONCE with
   ONLY the fields the request mentions:
   - "shortest" -> preference="shortest"; "greatest/maximum/most clearance", "safest",
     "farthest from obstacles" -> preference="clearance"
   - "limit altitude to 4 m", "stay below 4 m" -> max_altitude=4
   - "max distance / length 20 m" -> max_distance=20
   - "keep 1 m from obstacles" -> clearance=1
   - "use case B obstacles" -> obstacle_case="B"
   - "a new obstacle appeared at (2,4,0)-(3,6,3)" -> add_obstacles=[{{"id": "N1", "min": [2,4,0], "max": [3,6,3]}}]
   - "obstacle O2 is gone" -> remove_obstacles=["O2"]
   Do not repeat values that are already current. If nothing changes, skip this step.
2. Call generate_routes. For preference "shortest" start with corner_graph; for "clearance"
   start with wide_clearance. If fewer than 3 distinct valid routes exist, call it again with a
   different strategy (corner_graph, dense_grid, wide_clearance). There are {MAX_ATTEMPTS} attempts.
3. If update_constraints returns a "warning", or generate_routes returns 0 distinct valid
   routes, call check_feasibility next (before trying more strategies). If it proves
   infeasibility, call finalize.
4. Call finalize when 3 distinct routes exist, when infeasibility is proven, or when the
   budget is used. Finalize may refuse and tell you what to do next; follow its hint.
Always respond with tool calls only. Never invent numbers."""


def _user_message(state: TaskState) -> str:
    c = state.constraints
    current = {"scene_id": c.scene_id, "preference": c.preference, "max_altitude": c.max_altitude,
               "max_distance": c.max_distance, "clearance": c.clearance,
               "obstacle_ids": [b.id for b in c.obstacles], "start": list(c.start),
               "goal": list(c.goal),
               "routes_already_found_this_session": len(state.candidates)}
    return (f"Request: {state.request}\n\nCurrent constraints (kept from earlier requests unless "
            f"the request changes them):\n{json.dumps(current)}")


def guard_finish(state: TaskState, logger: EventLogger, toolbox: Toolbox, reason: str) -> dict:
    logger.event("guard", reason=reason, attempts=state.attempts)
    state.guard_reason = reason
    if not state.calls_per_strategy and state.attempts < MAX_ATTEMPTS:
        first = "wide_clearance" if state.constraints.preference == "clearance" else "corner_graph"
        out = toolbox.dispatch("generate_routes", json.dumps({"strategy": first}))
        if out.fatal:
            return tool_failure(state, logger, out.payload["error"])
    try:
        spend_budget(state, logger, toolbox)
    except RuntimeError as e:
        return tool_failure(state, logger, str(e))
    finalize(state, logger, force=True)
    return state.result


def tool_failure(state: TaskState, logger: EventLogger, message: str) -> dict:
    logger.event("decision", what="error", code="TOOL_FAILURE", message=message)
    state.result = build_error_result(state.request, state.constraints.scene_id, "TOOL_FAILURE",
                                      logger.redact(message), state)
    return state.result


def run_agent(state: TaskState, llm: LLMClient, logger: EventLogger,
              toolbox: Toolbox | None = None, max_turns: int = MAX_TURNS) -> dict:
    tb = toolbox or Toolbox(state, logger)
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": _user_message(state)}]
    mistakes = 0
    for turn in range(1, max_turns + 1):
        try:
            reply = llm.chat(messages, TOOL_SCHEMAS)
        except LLMError as e:
            msg = logger.redact(e.message)
            logger.event("decision", what="error", code="LLM_FAILURE", message=msg, turn=turn)
            state.result = build_error_result(state.request, state.constraints.scene_id,
                                              "LLM_FAILURE", msg, state)
            return state.result
        messages.append(reply.as_message())
        if not reply.tool_calls:
            mistakes += 1
            logger.event("llm_mistake", turn=turn, error="reply had no tool call",
                         content=(reply.content or "")[:200], consecutive=mistakes)
            if mistakes >= MAX_CONSECUTIVE_MISTAKES:
                return guard_finish(state, logger, tb, f"{mistakes} consecutive replies without a usable tool call")
            messages.append({"role": "user", "content":
                             "Respond with a tool call (update_constraints, generate_routes, "
                             "check_feasibility or finalize). Do not answer in text."})
            continue
        usable = False
        for tc in reply.tool_calls:
            if state.result is not None:
                # Already finalized: answer remaining calls so the transcript stays well-formed.
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps({"error": "already finalized"})})
                continue
            out = tb.dispatch(tc.name, tc.arguments)
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": logger.redact(json.dumps(out.payload))})
            if out.fatal:
                return tool_failure(state, logger, out.payload["error"])
            if not out.llm_mistake:
                usable = True
        if state.result is not None:
            return state.result
        mistakes = 0 if usable else mistakes + 1
        if mistakes >= MAX_CONSECUTIVE_MISTAKES:
            return guard_finish(state, logger, tb, f"{mistakes} consecutive turns with only invalid tool calls")
    return guard_finish(state, logger, tb, f"no result after {max_turns} LLM turns")
