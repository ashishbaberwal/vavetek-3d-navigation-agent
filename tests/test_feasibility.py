import pytest

from agent.feasibility import prove_infeasible
from agent.planner import STRATEGIES, generate
from agent.scene import Box, load_scene

from conftest import DATASETS


@pytest.fixture(scope="module")
def case_a():
    return load_scene(DATASETS / "case_a.json")


@pytest.fixture(scope="module")
def case_b():
    return load_scene(DATASETS / "case_b.json")


def test_case_c_proof():
    c = load_scene(DATASETS / "case_c.json")
    p = prove_infeasible(c)
    assert p and p.code == "WALL_SEPARATES_START_GOAL" and "wall" in p.reason
    assert not generate("corner_graph", c).routes


def test_feasible_scenes_have_no_proof(case_a, case_b):
    assert prove_infeasible(case_a) is None
    assert prove_infeasible(case_b) is None


def test_gap_exactly_wide_enough_is_not_called_infeasible(case_b):
    # Wall with a 1.0 m slot: with 0.5 m clearance only y = 2.5 passes. Not infeasible.
    c = case_b.with_changes(obstacles=(
        Box("lo", (4, 0, 0), (6, 2, 10)), Box("hi", (4, 3, 0), (6, 10, 10))))
    assert prove_infeasible(c) is None
    assert generate("corner_graph", c).routes


def test_slot_slightly_too_narrow_is_infeasible(case_b):
    c = case_b.with_changes(obstacles=(
        Box("lo", (4, 0, 0), (6, 2, 10)), Box("hi", (4, 2.9, 0), (6, 10, 10))))
    p = prove_infeasible(c)
    assert p and p.code == "WALL_SEPARATES_START_GOAL"
    assert "lo" in p.reason and "hi" in p.reason


def test_start_goal_and_distance_proofs(case_a):
    assert prove_infeasible(case_a.with_changes(start=(4.2, 5, 2))).code == "START_OR_GOAL_INVALID"
    assert prove_infeasible(case_a.with_changes(max_altitude=1.5)).code == "START_OR_GOAL_INVALID"
    assert prove_infeasible(case_a.with_changes(max_distance=7.9)).code == "DISTANCE_LIMIT"


def test_distance_limit_too_tight_but_not_provable(case_a):
    # Straight line is 8 m, but going around O1 needs ~10 m: no proof, so not_found later.
    c = case_a.with_changes(max_distance=9.0)
    assert prove_infeasible(c) is None
    for s in STRATEGIES:
        assert not generate(s, c).routes


def test_zero_clearance_start_on_face_finds_routes(case_a):
    # Start lies on O1's face; with clearance 0 flying along the face is valid.
    c = case_a.with_changes(clearance=0.0, start=(4.0, 5.0, 2.0))
    assert prove_infeasible(c) is None
    res = generate("corner_graph", c)
    assert res.routes and all(r.min_clearance >= -1e-6 for r in res.routes)


@pytest.mark.parametrize("bounds_max, max_alt, box_max, route", [
    # passage only exists 1e-6 beyond the y bound
    ((10, 10, 5), 5, (5, 9.0000015, 6), [(1, 5, 2), (2.9, 10.0000009, 2), (6.1, 10.0000009, 2), (9, 5, 2)]),
    # passage only exists 1e-6 above the altitude cap
    ((10, 10, 8), 5, (5, 11, 4.0000015), [(1, 5, 2), (2.9, 5, 5.0000009), (6.1, 5, 5.0000009), (9, 5, 2)]),
])
def test_proof_respects_the_tolerance_band(case_a, bounds_max, max_alt, box_max, route):
    from agent.validator import validate_route
    c = case_a.with_changes(bounds_max=bounds_max, max_altitude=max_alt, max_distance=100.0,
                            clearance=1.0, obstacles=(Box("O0", (4, -1, -1), box_max),))
    assert validate_route(route, c).valid          # a valid route exists (within 1e-6)
    assert prove_infeasible(c) is None             # so the proof must not claim infeasible
