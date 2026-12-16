import pytest

from agent.planner import STRATEGIES, generate
from agent.ranking import Route, compare, is_distinct, rank, select_distinct, separation
from agent.scene import Box, load_obstacle_case, load_scene
from agent.validator import validate_route

from conftest import DATASETS


@pytest.fixture(scope="module")
def case_a():
    return load_scene(DATASETS / "case_a.json")


@pytest.fixture(scope="module")
def case_b():
    return load_scene(DATASETS / "case_b.json")


# ---------------- ranking and distinctness ----------------

def R(length, clearance, wps=((0, 0, 0), (1, 0, 0))):
    return Route([tuple(p) for p in wps], length, clearance)


def test_shortest_ranking_with_ties():
    a, b, c = R(10.0, 0.5), R(10.0005, 0.9), R(9.0, 0.1)
    assert rank([a, b, c], "shortest") == [c, b, a]   # a/b tie on length -> more clearance wins


def test_clearance_ranking_with_ties():
    a, b, c = R(12.0, 1.0), R(10.0, 1.0004), R(20.0, 3.0)
    assert rank([a, b, c], "clearance") == [c, b, a]  # a/b tie on clearance -> shorter wins


def test_tie_breaks_on_waypoint_count_then_order():
    a = R(10, 1, [(0, 0, 0), (1, 1, 0), (2, 0, 0)])
    b = R(10, 1, [(0, 0, 0), (2, 0, 0)])
    c = R(10, 1, [(0, 0, 0), (0, 1, 0), (2, 0, 0)])
    assert rank([a, b, c], "shortest") == [b, c, a]
    assert compare(a, a, "shortest") == 0


def test_distinctness_threshold():
    base = R(8, 1, [(0, 0, 0), (8, 0, 0)])
    near = R(8, 1, [(0, 0, 0), (4, 1.4, 0), (8, 0, 0)])
    far = R(8, 1, [(0, 0, 0), (4, 2.2, 0), (8, 0, 0)])
    assert not is_distinct(base, near)
    assert is_distinct(base, far) and separation(far, base) == pytest.approx(2.2)
    assert select_distinct([base, near, far], "shortest") == [base, far]


def test_distinct_must_hold_in_both_directions():
    base = R(8, 1, [(0, 0, 0), (8, 0, 0)])
    detour = R(8, 1, [(0, 0, 0), (4, 1.7, 0), (8, 0, 0)])
    assert separation(detour, base) == pytest.approx(1.7)           # detour -> base: far enough
    assert separation(base, detour) == pytest.approx(6.8 / (16 + 1.7 ** 2) ** 0.5)  # 1.565 back
    assert is_distinct(base, detour, 1.5) and not is_distinct(base, detour, 1.6)
    spur = R(9, 1, [(0, 0, 0), (4, 0, 0), (4, 2, 0), (4, 0, 0), (8, 0, 0)])  # out-and-back spur
    assert separation(spur, base) == pytest.approx(2.0) and separation(base, spur) < 1e-9
    assert not is_distinct(base, spur)                               # one direction is not enough


# ---------------- planner ----------------

@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_returned_route_is_valid(case_b, strategy):
    res = generate(strategy, case_b)
    assert res.routes, strategy
    for r in res.routes:
        assert validate_route(r.waypoints, case_b).valid
        assert len(r.waypoints) <= 30


def test_case_a_three_distinct_routes(case_a):
    res = generate("corner_graph", case_a)
    assert [x.waypoints for x in res.rejected][0] == [case_a.start, case_a.goal]  # direct line
    sel = select_distinct(res.routes, "shortest")
    assert len(sel) == 3
    for i in range(3):
        for j in range(i + 1, 3):
            assert is_distinct(sel[i], sel[j], 1.6)
    assert sel[0].length <= 10.277 + 1e-9            # at least as short as the example's R1
    assert sel[0].length == min(r.length for r in res.routes)


def test_case_b_uses_the_one_metre_gap(case_b):
    res = generate("corner_graph", case_b)
    best = select_distinct(res.routes, "shortest")[0]
    ys = {round(p[1], 6) for p in best.waypoints[1:-1]}
    assert ys == {2.5} and best.min_clearance == pytest.approx(0.5, abs=1e-6)
    assert all(p[2] <= 4 for r in res.routes for p in r.waypoints)


def test_case_b_wide_clearance(case_b):
    res = generate("wide_clearance", case_b)
    top = select_distinct(res.routes, "clearance")[0]
    assert top.min_clearance > 1.4   # far wider than the 0.5 m gap route


def test_follow_up_constraints_from_case_b_file(case_a):
    sid, obs = load_obstacle_case(DATASETS, "case B")
    c = case_a.with_changes(scene_id=sid, obstacles=obs, max_altitude=4)
    assert c.max_distance == 30 and c.clearance == 0.5
    res = generate("corner_graph", c)
    assert res.routes and all(validate_route(r.waypoints, c).valid for r in res.routes)


def test_no_obstacles(case_a):
    c = case_a.with_changes(obstacles=())
    res = generate("corner_graph", c)
    assert res.routes[0].waypoints == [c.start, c.goal]
    assert res.routes[0].min_clearance == float("inf")


def test_unknown_strategy(case_a):
    with pytest.raises(ValueError):
        generate("teleport", case_a)
