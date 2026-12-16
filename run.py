"""Command-line entry point.

    python run.py --scene datasets/case_a.json \
        --request "Find three routes and recommend the shortest." \
        --out result.json [--session session.json] [--log logs/run.jsonl]

Exit code 0 whenever a result file was written (including infeasible and error results).
"""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agent.config import ConfigError, LLMConfig, load_config
from agent.llm import LLMClient, OpenAICompatibleClient
from agent.logs import EventLogger
from agent.loop import run_agent
from agent.output import (
    build_error_result, carry_overrides, check_schema, constraints_from_session, load_session,
    save_session, session_routes, write_json_atomic,
)
from agent.scene import SceneError, load_scene
from agent.state import TaskState
from agent.tools import Toolbox

ROOT = Path(__file__).resolve().parent
LLMFactory = Callable[[LLMConfig | None, EventLogger], LLMClient]


def default_llm_factory(cfg: LLMConfig | None, logger: EventLogger) -> LLMClient:
    return OpenAICompatibleClient(cfg, logger)


def parse_args(argv):
    p = argparse.ArgumentParser(description="3D navigation agent")
    p.add_argument("--scene", required=True, type=Path)
    p.add_argument("--request", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--session", type=Path)
    p.add_argument("--log", type=Path, help="JSON-lines log file (default: logs/run-<time>-<id>.jsonl)")
    p.add_argument("--simulate-tool-failures", type=int, default=0, metavar="N",
                   help="demo only: make the first N generate_routes executions raise, to show tool retries")
    return p.parse_args(argv)


def simulated_failures(n: int):
    """Fault hook for demos: the first n executions of generate_routes raise."""
    count = {"left": n}

    def hook(name: str, attempt: int) -> None:
        if name == "generate_routes" and count["left"] > 0:
            count["left"] -= 1
            raise RuntimeError("simulated tool failure (--simulate-tool-failures)")
    return hook


def main(argv: list[str] | None = None, llm_factory: LLMFactory | None = None,
         config: LLMConfig | None = None, toolbox_hook=None) -> int:
    args = parse_args(argv)
    out = args.out.resolve()
    for other, flag in ((args.scene, "--scene"), (args.session, "--session"), (args.log, "--log")):
        if other is not None and other.resolve() == out:
            print(f"error: --out must not be the same file as {flag}", file=sys.stderr)
            return 2
    run_id = uuid.uuid4().hex[:8]
    log_path = args.log or ROOT / "logs" / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{run_id}.jsonl"
    logger = EventLogger(log_path, run_id)
    logger.event("run_start", scene=str(args.scene), request=args.request, out=str(args.out),
                 session=str(args.session) if args.session else None)
    state: TaskState | None = None
    scene_id = args.scene.stem
    if toolbox_hook is None and args.simulate_tool_failures > 0:
        toolbox_hook = simulated_failures(args.simulate_tool_failures)
        logger.event("config", simulate_tool_failures=args.simulate_tool_failures)
    try:
        result = _run(args, logger, llm_factory or default_llm_factory, config, toolbox_hook)
    except Exception as e:  # noqa: BLE001 - last line of defence: still write a result
        logger.event("decision", what="error", code="OTHER", message=f"{type(e).__name__}: {e}")
        result = build_error_result(args.request, scene_id, "OTHER",
                                    logger.redact(f"unexpected {type(e).__name__}: {e}"), state)
    try:
        write_json_atomic(args.out, result)
    except OSError as e:
        logger.event("run_end", written=False, error=str(e))
        print(f"error: could not write {args.out}: {e}", file=sys.stderr)
        return 1
    logger.event("run_end", written=True, status=result["status"], out=str(args.out),
                 attempts=result["attempts"])
    print(f"{result['status']}: {result['explanation']}")
    print(f"result: {args.out}  log: {log_path}")
    return 0


def _run(args, logger: EventLogger, llm_factory: LLMFactory, config, toolbox_hook) -> dict:
    request = args.request
    try:
        base = load_scene(args.scene)
    except SceneError as e:
        logger.event("decision", what="error", code="MALFORMED_INPUT", message=e.message)
        return build_error_result(request, e.scene_id, "MALFORMED_INPUT", e.message)
    if not request.strip():
        logger.event("decision", what="error", code="MALFORMED_INPUT", message="empty request")
        return build_error_result(request, base.scene_id, "MALFORMED_INPUT", "the request is empty")

    scene_path = args.scene.resolve()
    constraints, carried, carried_rej = base, [], []
    if args.session:
        try:
            sess = load_session(args.session)
            if sess and sess.get("base_scene") == str(scene_path):
                constraints = constraints_from_session(sess)
                carried, carried_rej = session_routes(sess, constraints)
                logger.event("session", action="resumed", file=str(args.session),
                             previous_requests=len(sess.get("history", [])),
                             constraints=constraints.to_dict(), routes_revalidated=len(carried))
            elif sess:
                constraints, carried_changes = carry_overrides(sess, base)
                logger.event("session", action="new_scene", file=str(args.session),
                             reason="--scene differs from the session's scene: obstacles, bounds, start "
                                    "and goal come from the new scene; earlier changes are kept",
                             carried_changes=carried_changes)
            else:
                logger.event("session", action="new", file=str(args.session))
        except SceneError as e:
            logger.event("decision", what="error", code="MALFORMED_INPUT", message=e.message)
            return build_error_result(request, base.scene_id, "MALFORMED_INPUT", e.message)

    state = TaskState(request=request, constraints=constraints, scene_dir=args.scene.parent,
                      candidates=list(carried), rejected=list(carried_rej))

    cfg = config
    if cfg is None and llm_factory is default_llm_factory:
        try:
            cfg = load_config()
        except ConfigError as e:
            logger.event("decision", what="error", code="LLM_FAILURE", message=str(e))
            return build_error_result(request, constraints.scene_id, "LLM_FAILURE",
                                      f"LLM configuration error: {e}", state)
    if cfg is not None:
        logger.add_secret(cfg.secret)
        logger.event("config", **cfg.masked())

    llm = llm_factory(cfg, logger)
    toolbox = Toolbox(state, logger, fault=toolbox_hook)
    result = run_agent(state, llm, logger, toolbox)

    errors = check_schema(result)
    if errors:
        logger.event("decision", what="error", code="OTHER", message="result failed schema", errors=errors[:10])
        result = build_error_result(request, constraints.scene_id, "OTHER",
                                    "internal result failed the schema: " + "; ".join(errors[:3]), state)
    if args.session and result["status"] != "error":
        save_session(args.session, scene_path, state, result, args.out)
        logger.event("session", action="saved", file=str(args.session))
    return result


if __name__ == "__main__":
    sys.exit(main())
