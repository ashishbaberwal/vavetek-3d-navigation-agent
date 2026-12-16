import json
import math
import random

import numpy as np
import pytest

from agent.geometry import (
    boxes_to_arrays, points_to_polyline_distance, sample_polyline,
    segment_box_distance, segments_min_distance, signed_box_distance,
)
from agent.scene import Box, SceneError, allowed_box, load_obstacle_case, load_scene
from agent.validator import validate_route

from conftest import DATASETS

O1 = Box("O1", (4, 3, 0), (6, 7, 5))


# ---------------- scene loading ----------------

def test_load_public_scenes():
    a = load_scene(DATASETS / "case_a.json")
    assert a.scene_id == "A" and a.clearance == 0.5 and len(a.obstacles) == 1
    b = load_scene(DATASETS / "case_b.json")
    assert [o.id for o in b.obstacles] == ["O1", "O2"] and b.max_altitude == 4
    assert allowed_box(b)[1] == (10, 10, 4)


@pytest.mark.parametrize("case", ["B", "b", "case b", "case_b", "Case B", "case_b.json"])
def test_obstacle_case_names(case):
    sid, obs = load_obstacle_case(DATASETS, case)
    assert sid == "B" and [o.id for o in obs] == ["O1", "O2"]


def _write(tmp_path, data, name="scene.json"):
    p = tmp_path / name
    p.write_text(data if isinstance(data, str) else json.dumps(data))
    return p


@pytest.mark.parametrize("mutate, needle", [
    (lambda d: d.pop("clearance"), "clearance"),
    (lambda d: d.__setitem__("start", [1, "5", 2]), "start[1]"),
    (lambda d: d.__setitem__("start", [1, 5]), "start"),
    (lambda d: d.__setitem__("max_altitude", True), "max_altitude"),
    (lambda d: d["obstacles"][0].__setitem__("min", [7, 3, 0]), "min.x"),
    (lambda d: d.__setitem__("preference", "fastest"), "preference"),
    (lambda d: d.__setitem__("max_distance", 0), "max_distance"),
    (lambda d: d.__setitem__("clearance", -1), "clearance"),
    (lambda d: d.__setitem__("obstacles", {"id": "x"}), "obstacles"),
])
def test_malformed_scene(tmp_path, mutate, needle):
    d = json.loads((DATASETS / "case_a.json").read_text())
    mutate(d)
    with pytest.raises(SceneError) as e:
        load_scene(_write(tmp_path, d))
    assert needle in e.value.message


def test_hostile_inputs_are_malformed_not_crashes(tmp_path):
    d = json.loads((DATASETS / "case_a.json").read_text())
    for bad, needle in [
        ('{"x": ' + "[" * 100_000 + "]" * 100_000 + "}", "invalid JSON"),       # deep nesting
        (json.dumps(d).replace('"max_distance": 30', '"max_distance": 1' + "0" * 400), "too large"),
        (json.dumps({**d, "bounds": {"min": [0, 0, 0], "max": [1e9, 10, 10]}}), "within"),
        (json.dumps({**d, "obstacles": [{"id": f"o{i}", "min": [0, 0, 0], "max": [1, 1, 1]}
                                         for i in range(201)]}), "at most 200"),
        (json.dumps(d).replace('"clearance": 0.5', '"clearance": NaN'), "finite"),
    ]:
        with pytest.raises(SceneError, match=needle):
            load_scene(_write(tmp_path, bad))
    big = tmp_path / "big.json"
    big.write_bytes(b" " * 5_000_001)
    with pytest.raises(SceneError, match="larger than"):
        load_scene(big)


def test_bad_json_and_missing_file(tmp_path):
    with pytest.raises(SceneError, match="invalid JSON"):
        load_scene(_write(tmp_path, "{not json"))
    with pytest.raises(SceneError, match="not found"):
        load_scene(tmp_path / "nope.json")


def test_no_obstacles_is_valid(tmp_path):
    d = json.loads((DATASETS / "case_a.json").read_text())
    d["obstacles"] = []
    assert load_scene(_write(tmp_path, d)).obstacles == ()


# ---------------- geometry ----------------

def test_signed_distance():
    assert signed_box_distance((3, 5, 2), O1) == pytest.approx(1.0)
    assert signed_box_distance((3, 2, 2), O1) == pytest.approx(math.sqrt(2))
    assert signed_box_distance((5, 5, 2), O1) == pytest.approx(-1.0)   # inside, 1 m deep
    assert signed_box_distance((4, 5, 2), O1) == pytest.approx(0.0)    # on the face


def test_ternary_matches_dense_sampling():
    rng = random.Random(0)
    for _ in range(200):
        a = [rng.uniform(0, 10) for _ in range(3)]
        b = [rng.uniform(0, 10) for _ in range(3)]
        exact = segment_box_distance(a, b, O1)
        samples = min(signed_box_distance([a[i] + t * (b[i] - a[i]) for i in range(3)], O1)
                      for t in np.linspace(0, 1, 4001))
        assert exact <= samples + 1e-9            # never larger than any sampled point
        assert exact >= samples - 0.01            # sampling misses at most a little


def test_vectorised_matches_scalar():
    rng = np.random.default_rng(1)
    A = rng.uniform(0, 10, (300, 3))
    B = rng.uniform(0, 10, (300, 3))
    boxes = [O1, Box("O2", (4, 0, 0), (6, 2, 9))]
    lo, hi = boxes_to_arrays(boxes)
    fast = segments_min_distance(A, B, lo, hi)
    slow = [min(segment_box_distance(a, b, bx) for bx in boxes) for a, b in zip(A, B)]
    assert np.allclose(fast, slow, atol=1e-9)


def test_prefiltered_check_matches_exact_including_zero_clearance():
    from agent.geometry import segments_clear
    rng = np.random.default_rng(3)
    A = rng.uniform(0, 10, (2000, 3))
    B = rng.uniform(0, 10, (2000, 3))
    boxes = [O1, Box("O2", (4, 0, 0), (6, 2, 9)), Box("far", (50, 50, 50), (51, 51, 51))]
    lo, hi = boxes_to_arrays(boxes)
    exact = segments_min_distance(A, B, lo, hi)
    for thr in (-1e-6, 0.0, 0.5, 1.5):
        assert np.array_equal(segments_clear(A, B, lo, hi, thr), exact >= thr), thr


def test_sampling_and_polyline_distance():
    pts = [(0, 0, 0), (1, 0, 0), (1, 1, 0)]
    s = sample_polyline(pts, 0.02)
    assert len(s) == 101 and np.allclose(s[-1], (1, 1, 0))
    d = points_to_polyline_distance(np.array([[0.5, 0.5, 0.0]]), pts)
    assert d[0] == pytest.approx(0.5)


# ---------------- validator ----------------

def test_example_routes_validate():
    a = load_scene(DATASETS / "case_a.json")
    example = json.loads((DATASETS.parent / "examples" / "sample_result_case_a.json").read_text())
    for r in example["routes"]:
        rep = validate_route(r["waypoints"], a)
        assert rep.valid, rep
        assert rep.length == pytest.approx(r["length_m"], abs=0.01)
        assert rep.min_clearance == pytest.approx(r["min_clearance_m"], abs=0.01)


def test_direct_line_rejected():
    a = load_scene(DATASETS / "case_a.json")
    rep = validate_route([a.start, a.goal], a)
    assert not rep.valid and rep.failed_checks == ["obstacle_clearance"]
    assert rep.min_clearance < 0   # goes through the box


def test_corner_cut_rejected_even_though_waypoints_are_valid():
    a = load_scene(DATASETS / "case_a.json")
    p, q = (3.45, 7.1, 2.0), (4.1, 7.6, 2.0)
    assert signed_box_distance(p, O1) >= 0.5 and signed_box_distance(q, O1) >= 0.5
    rep = validate_route([a.start, p, q, (6.6, 7.6, 2.0), a.goal], a)
    assert not rep.valid and rep.failed_checks == ["obstacle_clearance"]
    assert rep.min_clearance == pytest.approx(0.34 / math.hypot(0.65, 0.5), abs=1e-6)


def test_touching_clearance_is_valid_case_b_gap():
    b = load_scene(DATASETS / "case_b.json")
    route = [b.start, (3.5, 2.5, 2.0), (6.5, 2.5, 2.0), b.goal]
    rep = validate_route(route, b)
    assert rep.valid and rep.min_clearance == pytest.approx(0.5, abs=1e-9)
    shifted = [b.start, (3.5, 2.5 - 1e-5, 2.0), (6.5, 2.5 - 1e-5, 2.0), b.goal]
    assert validate_route(shifted, b).failed_checks == ["obstacle_clearance"]


def test_bounds_altitude_distance_and_structure():
    b = load_scene(DATASETS / "case_b.json")
    over = [b.start, (1, 5, 6), (9, 5, 6), b.goal]           # over O1 breaks the 4 m cap
    rep = validate_route(over, b)
    assert "altitude" in rep.failed_checks and "obstacle_clearance" not in rep.failed_checks
    out = [b.start, (1, 11, 2), (9, 11, 2), b.goal]
    assert "bounds" in validate_route(out, b).failed_checks
    far = b.with_changes(max_distance=10.0)
    assert "distance" in validate_route([b.start, (1, 9, 2), (9, 9, 2), b.goal], far).failed_checks
    assert "wrong_start" in validate_route([(0, 0, 0), b.goal], b).structural_errors
    many = [b.start] + [(1, 9, 2)] * 30 + [b.goal]
    assert "too_many_waypoints" in validate_route(many, b).structural_errors
