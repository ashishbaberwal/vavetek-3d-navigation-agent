"""End-to-end runs of run.py with a stubbed LLM. No network, no .env, no key."""
import json

import openai
import pytest

import run
from agent.config import load_config
from agent.llm import LLMError, LLMReply, StubLLM, ToolCall, call, reply
from agent.output import check_schema
from agent.validator import validate_route
from agent.scene import load_scene

from conftest import DATASETS, SCHEMA

FAKE_KEY = "sk-test-SECRET-abcdef"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("tests must not construct a real OpenAI client")
    monkeypatch.setattr(openai, "OpenAI", boom)


def go(tmp_path, scene, request, script, session=None, name="out.json", hook=None,
       config=None, scene_dir=DATASETS):
    out = tmp_path / name
    log = tmp_path / "run.jsonl"
    argv = ["--scene", str(scene_dir / scene) if isinstance(scene, str) else str(scene),
            "--request", request, "--out", str(out), "--log", str(log)]
    if session:
        argv += ["--session", str(session)]
    stubs = []

    def factory(cfg, logger):
        s = StubLLM(script, logger)
        stubs.append(s)
        return s
    code = run.main(argv, llm_factory=factory, config=config, toolbox_hook=hook)
    result = json.loads(out.read_text())
    events = [json.loads(l) for l in log.read_text().splitlines()]
    events = [e for e in events if e["run_id"] == events[-1]["run_id"]]   # this run only
    assert check_schema(result, SCHEMA) == [], check_schema(result, SCHEMA)
    return code, result, events, stubs


def kinds(events, kind):
    return [e for e in events if e["event"] == kind]


A_SCRIPT = lambda: [reply(call("update_constraints", preference="shortest")),
                    reply(call("generate_routes", strategy="corner_graph")),
                    reply(call("finalize"))]


# ---------------- success and session ----------------

def test_case_a_success(tmp_path):
    code, r, ev, _ = go(tmp_path, "case_a.json", "Find three routes and recommend the shortest.", A_SCRIPT())
    assert code == 0 and r["status"] == "ok" and r["recommended_route_id"] == "R1"
    assert len(r["routes"]) == 3 and r["attempts"] == 1 and r["max_attempts"] == 12
    lengths = [x["length_m"] for x in r["routes"]]
    assert lengths == sorted(lengths)
    a = load_scene(DATASETS / "case_a.json")
    for x in r["routes"]:
        assert validate_route(x["waypoints"], a).valid
    assert r["rejected_routes"][0]["failed_checks"] == ["obstacle_clearance"]
    assert f"{lengths[0]:.3f}" in r["explanation"]           # explanation quotes computed numbers
    assert kinds(ev, "tool_call") and kinds(ev, "validation") and kinds(ev, "decision")


def test_session_follow_ups_keep_constraints(tmp_path):
    sess = tmp_path / "session.json"
    go(tmp_path, "case_a.json", "Find three routes and recommend the shortest.", A_SCRIPT(), sess, "a.json")
    _, rb, ev, _ = go(tmp_path, "case_a.json", "Use case B obstacles and limit altitude to 4 m.",
                      [reply(call("update_constraints", obstacle_case="B", max_altitude=4)),
                       reply(call("generate_routes", strategy="corner_graph")),
                       reply(call("finalize"))], sess, "b.json")
    ca = rb["constraints_applied"]
    assert rb["scene_id"] == "B" and ca["obstacle_ids"] == ["O1", "O2"] and ca["max_altitude"] == 4
    assert ca["max_distance"] == 30 and ca["clearance"] == 0.5 and rb["preference"] == "shortest"
    assert rb["status"] in ("ok", "partial") and rb["routes"]
    assert any(all(abs(p[1] - 2.5) < 1e-6 for p in x["waypoints"][1:-1]) for x in rb["routes"])
    assert kinds(ev, "session")[0]["action"] == "resumed"

    _, rc, _, _ = go(tmp_path, "case_a.json",
                     "Now find the route with the greatest clearance among the feasible routes.",
                     [reply(call("update_constraints", preference="clearance")),
                      reply(call("generate_routes", strategy="wide_clearance")),
                      reply(call("finalize"))], sess, "c.json")
    assert rc["preference"] == "clearance" and rc["constraints_applied"]["max_altitude"] == 4
    clr = [x["min_clearance_m"] for x in rc["routes"]]
    assert clr == sorted(clr, reverse=True) and clr[0] > 1.0
    assert clr[0] >= max(x["min_clearance_m"] for x in rb["routes"])


# ---------------- infeasible / not_found ----------------

def test_case_c_infeasible(tmp_path):
    code, r, ev, _ = go(tmp_path, "case_c.json", "Find the shortest route.",
                        [reply(call("generate_routes", strategy="corner_graph")),
                         reply(call("check_feasibility")), reply(call("finalize"))])
    assert code == 0 and r["status"] == "infeasible" and r["routes"] == []
    assert r["shortfall"]["kind"] == "proven" and r["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"
    assert "wall" in r["shortfall"]["reason"] and kinds(ev, "proof")[0]["proven"]


def test_not_found_uses_whole_budget(tmp_path):
    d = json.loads((DATASETS / "case_a.json").read_text())
    d["max_distance"] = 9.0          # straight line 8 m, detour ~10 m: impossible but not provable
    p = tmp_path / "tight.json"
    p.write_text(json.dumps(d))
    code, r, ev, _ = go(tmp_path, p, "Find the shortest route.",
                        [reply(call("generate_routes", strategy="corner_graph")),
                         reply(call("finalize")), reply(call("finalize"))])
    assert r["status"] == "not_found" and r["attempts"] == 12
    assert r["shortfall"]["kind"] == "budget_exhausted"
    assert kinds(ev, "guard")      # second finalize: code spent the remaining budget


# ---------------- invalid route ----------------

def test_invalid_routes_are_never_reported(tmp_path):
    _, r, ev, _ = go(tmp_path, "case_a.json", "Find three routes.", A_SCRIPT())
    rejected = [e for e in kinds(ev, "validation") if not e["valid"]]
    assert rejected and rejected[0]["failed_checks"] == ["obstacle_clearance"]
    for x in r["routes"]:
        assert x["validation"]["status"] == "valid"
    reported = {json.dumps(x["waypoints"]) for x in r["routes"]}
    assert all(json.dumps(x["waypoints"]) not in reported for x in r["rejected_routes"])


# ---------------- malformed input ----------------

@pytest.mark.parametrize("content", [
    '{"id": "A"}',                                       # missing keys
    '{not json',                                         # bad JSON
    None,                                                # string coordinate (built below)
])
def test_malformed_scene_gives_error_and_exit_0(tmp_path, content):
    if content is None:
        d = json.loads((DATASETS / "case_a.json").read_text())
        d["goal"] = [9, "5", 2]
        content = json.dumps(d)
    p = tmp_path / "bad.json"
    p.write_text(content)
    code, r, _, stubs = go(tmp_path, p, "Find a route.", [])
    assert code == 0 and r["status"] == "error" and r["error"]["code"] == "MALFORMED_INPUT"
    assert r["constraints_applied"] is None and r["routes"] == []
    assert not stubs   # LLM never called


def test_missing_scene_file(tmp_path):
    code, r, _, _ = go(tmp_path, tmp_path / "nope.json", "Find a route.", [])
    assert code == 0 and r["error"]["code"] == "MALFORMED_INPUT"


def test_corrupt_session_file(tmp_path):
    sess = tmp_path / "s.json"
    sess.write_text("garbage")
    code, r, _, _ = go(tmp_path, "case_a.json", "Find a route.", [], sess)
    assert code == 0 and r["error"]["code"] == "MALFORMED_INPUT"


def test_unknown_obstacle_case_is_fed_back(tmp_path):
    _, r, ev, stubs = go(tmp_path, "case_a.json", "Use case Z obstacles.",
                         [reply(call("update_constraints", obstacle_case="Z")),
                          reply(call("generate_routes", strategy="corner_graph")),
                          reply(call("finalize"))])
    assert r["status"] == "ok" and r["constraints_applied"]["obstacle_ids"] == ["O1"]
    assert "not found" in stubs[0].calls[1][-1]["content"]


# ---------------- tool failure ----------------

def test_tool_failure_recovers(tmp_path):
    def flaky(name, attempt):
        if name == "generate_routes" and attempt < 2:
            raise RuntimeError("simulated planner crash")
    _, r, ev, _ = go(tmp_path, "case_a.json", "Find three routes.", A_SCRIPT(), hook=flaky)
    assert r["status"] == "ok" and r["attempts"] == 1
    assert len(kinds(ev, "tool_retry")) == 2


def test_tool_failure_gives_up_after_three_retries(tmp_path):
    def broken(name, attempt):
        if name == "generate_routes":
            raise RuntimeError("simulated planner crash")
    code, r, ev, _ = go(tmp_path, "case_a.json", "Find three routes.", A_SCRIPT(), hook=broken)
    assert code == 0 and r["status"] == "error" and r["error"]["code"] == "TOOL_FAILURE"
    assert len(kinds(ev, "tool_retry")) == 3


# ---------------- LLM failures and mistakes ----------------

def test_llm_failure_gives_error(tmp_path):
    code, r, _, _ = go(tmp_path, "case_a.json", "Find three routes.",
                       [LLMError("LLM call failed (timeout, after 3 retries)", True)])
    assert code == 0 and r["status"] == "error" and r["error"]["code"] == "LLM_FAILURE"


def test_llm_mistakes_trigger_guard(tmp_path):
    script = [LLMReply("Sure! Here are some routes.", []),
              reply(ToolCall("x1", "teleport", "{}")),
              reply(ToolCall("x2", "generate_routes", "{strategy: corner")),]
    _, r, ev, stubs = go(tmp_path, "case_a.json", "Find three routes.", script)
    assert r["status"] == "ok" and len(r["routes"]) == 3 and r["guard"]
    assert len(kinds(ev, "llm_mistake")) == 3 and kinds(ev, "guard")
    assert "unknown tool" in stubs[0].calls[2][-1]["content"]


def test_mistake_then_correction(tmp_path):
    script = [reply(ToolCall("x1", "generate_routes", '{"strategy": "fastest"}')),
              reply(call("generate_routes", strategy="corner_graph")),
              reply(call("finalize"))]
    _, r, ev, _ = go(tmp_path, "case_a.json", "Find three routes.", script)
    assert r["status"] == "ok" and "guard" not in r and r["attempts"] == 1


def test_finalize_refused_then_llm_continues(tmp_path):
    script = [reply(call("update_constraints", obstacle_case="B", max_altitude=4, preference="clearance")),
              reply(call("finalize")),
              reply(call("generate_routes", strategy="wide_clearance")),
              reply(call("finalize"))]
    _, r, ev, stubs = go(tmp_path, "case_a.json", "Use case B, 4 m cap, most clearance.", script)
    assert "refused" in stubs[0].calls[2][-1]["content"]
    assert r["status"] == "ok" and r["attempts"] >= 1


def test_turn_limit_guard(tmp_path):
    loop = [reply(call("check_feasibility"))] * 25
    _, r, ev, _ = go(tmp_path, "case_a.json", "Find three routes.", loop)
    assert r["status"] == "ok" and "LLM turns" in r["guard"]


def test_missing_llm_config_gives_error(tmp_path, monkeypatch):
    for v in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.setenv(v, "")
    out = tmp_path / "o.json"
    monkeypatch.setattr("run.load_config", lambda: load_config({"LLM_PROVIDER": "openai_compatible"}))
    code = run.main(["--scene", str(DATASETS / "case_a.json"), "--request", "x", "--out", str(out),
                     "--log", str(tmp_path / "l.jsonl")])
    r = json.loads(out.read_text())
    assert code == 0 and r["error"]["code"] == "LLM_FAILURE" and "LLM_BASE_URL" in r["error"]["message"]


# ---------------- misc ----------------

def test_no_obstacles(tmp_path):
    d = json.loads((DATASETS / "case_a.json").read_text())
    d["obstacles"] = []
    p = tmp_path / "empty.json"
    p.write_text(json.dumps(d))
    _, r, _, _ = go(tmp_path, p, "Find three routes.", A_SCRIPT())
    assert r["status"] == "ok" and r["routes"][0]["length_m"] == 8.0
    assert "unbounded" in r["explanation"]


def test_key_never_written(tmp_path):
    cfg = load_config({"LLM_PROVIDER": "openai_compatible", "LLM_BASE_URL": "https://x.invalid/v1",
                       "LLM_API_KEY": FAKE_KEY, "LLM_MODEL": "m"})
    sess = tmp_path / "s.json"
    script = [LLMError(f"auth failed for key {FAKE_KEY}")]
    go(tmp_path, "case_a.json", "Find three routes.", A_SCRIPT(), sess, config=cfg)
    go(tmp_path, "case_a.json", "again", script, sess, "o2.json", config=cfg)
    for f in tmp_path.iterdir():
        assert FAKE_KEY not in f.read_text(), f.name


def test_simulate_tool_failures_flag(tmp_path):
    out, log = tmp_path / "o.json", tmp_path / "l.jsonl"
    code = run.main(["--scene", str(DATASETS / "case_a.json"), "--request", "Find three routes.",
                     "--out", str(out), "--log", str(log), "--simulate-tool-failures", "2"],
                    llm_factory=lambda cfg, logger: StubLLM(A_SCRIPT(), logger))
    r = json.loads(out.read_text())
    ev = [json.loads(l) for l in log.read_text().splitlines()]
    assert code == 0 and r["status"] == "ok" and len(kinds(ev, "tool_retry")) == 2


def test_new_obstacle_appears_and_is_removed(tmp_path):
    sess = tmp_path / "s.json"
    go(tmp_path, "case_a.json", "Find three routes.", A_SCRIPT(), sess, "a.json")
    new = {"id": "N1", "min": [1.5, 6.0, 0], "max": [2.5, 10, 9]}
    _, r, ev, _ = go(tmp_path, "case_a.json", "A new obstacle appeared at (1.5,6,0)-(2.5,10,9).",
                     [reply(call("update_constraints", add_obstacles=[new])),
                      reply(call("generate_routes", strategy="corner_graph")),
                      reply(call("finalize"))], sess, "b.json")
    assert r["constraints_applied"]["obstacle_ids"] == ["O1", "N1"]
    assert r["constraints_applied"]["max_distance"] == 30 and r["scene_id"] == "A"
    c = load_scene(DATASETS / "case_a.json").with_changes(
        obstacles=load_scene(DATASETS / "case_a.json").obstacles + (
            __import__("agent.scene", fromlist=["Box"]).Box("N1", (1.5, 6.0, 0), (2.5, 10, 9)),))
    assert r["routes"] and all(validate_route(x["waypoints"], c).valid for x in r["routes"])
    dropped = [e for e in ev if e["event"] == "decision" and e.get("what") == "constraints_changed"]
    assert dropped and dropped[0]["routes_dropped"] >= 1      # old +y route now hits N1
    _, r2, _, _ = go(tmp_path, "case_a.json", "N1 is gone.",
                     [reply(call("update_constraints", remove_obstacles=["N1"])),
                      reply(call("finalize"))], sess, "c.json")
    assert r2["constraints_applied"]["obstacle_ids"] == ["O1"] and r2["status"] == "ok"


def test_bad_obstacle_changes_are_fed_back(tmp_path):
    script = [reply(call("update_constraints", add_obstacles=[{"id": "O1", "min": [0, 0, 0], "max": [1, 1, 1]}])),
              reply(call("update_constraints", remove_obstacles=["nope"])),
              reply(call("generate_routes", strategy="corner_graph")),    # a valid call resets the guard
              reply(call("update_constraints", add_obstacles=[{"id": "Z", "min": [3, 0, 0], "max": [1, 1, 1]}])),
              reply(call("finalize"))]
    _, r, ev, stubs = go(tmp_path, "case_a.json", "Find three routes.", script)
    msgs = [m["content"] for m in stubs[0].calls[-1] if m["role"] == "tool"]
    assert "already exist" in msgs[0] and "no obstacle" in msgs[1] and "greater than" in msgs[3]
    assert r["status"] == "ok" and r["constraints_applied"]["obstacle_ids"] == ["O1"] and "guard" not in r


def test_unknown_tool_argument_is_fed_back(tmp_path):
    script = [reply(call("generate_routes", strategy="corner_graph", speed="fast")),
              reply(call("generate_routes", strategy="corner_graph")),
              reply(call("finalize"))]
    _, r, ev, stubs = go(tmp_path, "case_a.json", "Find three routes.", script)
    assert "unknown argument" in stubs[0].calls[1][-1]["content"] and r["attempts"] == 1


def test_many_obstacles_stay_fast(tmp_path):
    import random, time
    rng = random.Random(7)
    d = json.loads((DATASETS / "case_c.json").read_text())       # the wall, plus 60 random boxes
    for i in range(60):
        x, y, z = rng.uniform(0, 9), rng.uniform(0, 9), rng.uniform(0, 8)
        d["obstacles"].append({"id": f"R{i}", "min": [x, y, z], "max": [x + 0.5, y + 0.3, z + 0.4]})
    d["obstacles"] = [o for o in d["obstacles"] if o["id"] == "wall" or
                      not (o["min"][0] < 1.6 and abs(o["min"][1] - 5) < 1.2) and
                      not (o["max"][0] > 8.4 and abs(o["min"][1] - 5) < 1.2)]
    p = tmp_path / "many.json"
    p.write_text(json.dumps(d))
    t = time.time()
    _, r, _, _ = go(tmp_path, p, "Find the shortest route.",
                    [reply(call("generate_routes", strategy="dense_grid")),
                     reply(call("generate_routes", strategy="wide_clearance")),
                     reply(call("check_feasibility")), reply(call("finalize"))])
    assert r["status"] in ("infeasible", "not_found") and not r["routes"]
    assert time.time() - t < 60
