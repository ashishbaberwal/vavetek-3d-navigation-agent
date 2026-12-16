"""Whole-route validation against the exact rules of the assignment.

A route is valid when:
  * it has 2..30 waypoints, starts at start and ends at goal;
  * every point of every segment is inside the bounds and at z <= max_altitude
    (the allowed space is a box, so checking the endpoints of each segment is enough);
  * every point of every segment is at distance >= clearance from every obstacle
    (exact per segment via ternary search, not by sampling);
  * total length <= max_distance.
Tolerance EPS = 1e-6: touching the clearance exactly is valid.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .geometry import dist, polyline_length, segment_min_distance
from .scene import EPS, Constraints

MAX_WAYPOINTS = 30
CHECKS = ("obstacle_clearance", "bounds", "altitude", "distance")


@dataclass
class ValidationReport:
    valid: bool
    failed_checks: list[str] = field(default_factory=list)
    structural_errors: list[str] = field(default_factory=list)
    length: float = 0.0
    min_clearance: float = math.inf
    checks: dict[str, bool] = field(default_factory=dict)


def validate_route(waypoints: Sequence[Sequence[float]], c: Constraints) -> ValidationReport:
    structural: list[str] = []
    pts = [tuple(float(v) for v in p) for p in waypoints]
    if len(pts) < 2:
        return ValidationReport(False, [], ["too_few_waypoints"], 0.0, math.inf,
                                {k: False for k in CHECKS})
    if len(pts) > MAX_WAYPOINTS:
        structural.append("too_many_waypoints")
    if dist(pts[0], c.start) > EPS:
        structural.append("wrong_start")
    if dist(pts[-1], c.goal) > EPS:
        structural.append("wrong_goal")

    lo, hi = c.bounds_min, c.bounds_max
    in_bounds = all(lo[i] - EPS <= p[i] <= hi[i] + EPS for p in pts for i in range(3))
    altitude_ok = all(p[2] <= c.max_altitude + EPS for p in pts)

    min_clear = math.inf
    for a, b in zip(pts[:-1], pts[1:]):
        min_clear = min(min_clear, segment_min_distance(a, b, c.obstacles))
    clearance_ok = min_clear >= c.clearance - EPS

    length = polyline_length(pts)
    distance_ok = length <= c.max_distance + EPS

    checks = {
        "obstacle_clearance": clearance_ok,
        "bounds": in_bounds,
        "altitude": altitude_ok,
        "distance": distance_ok,
    }
    failed = [k for k in CHECKS if not checks[k]]
    return ValidationReport(
        valid=not failed and not structural,
        failed_checks=failed,
        structural_errors=structural,
        length=length,
        min_clearance=min_clear,
        checks=checks,
    )
