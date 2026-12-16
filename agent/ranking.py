"""Route metrics, distinctness and ranking (rules from the assignment).

Distinct (rule): some point of one route is at least 1.5 m from every point of the other,
checked in both directions on points sampled every 0.02 m. We take the strict reading:
it must hold in BOTH directions (A has a point far from B, and B has a point far from A).
We measure from each 0.02 m sample to the *exact* polyline of the other route, which is
never larger than the distance to its samples, so our test is at least as strict as the
rule. Selection uses 1.6 m (DISTINCT_TARGET) instead of 1.5 m, for margin.

Ranking: shortest = ascending length; clearance = descending min clearance.
Primary values within 0.001 m tie; then the other metric; then fewer waypoints;
then lexicographic waypoint order. Rank 1 is the recommended route.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cmp_to_key
from typing import Sequence

from .geometry import points_to_polyline_distance, sample_polyline

TIE = 0.001
DISTINCT_RULE = 1.5      # the assignment's threshold
DISTINCT_TARGET = 1.6    # what we require, for margin against the grader's sampling
SAMPLE_STEP = 0.02


@dataclass
class Route:
    waypoints: list[tuple[float, float, float]]
    length: float
    min_clearance: float          # math.inf when the scene has no obstacles
    strategy: str = ""
    _samples: object = field(default=None, repr=False, compare=False)

    def samples(self):
        if self._samples is None:
            self._samples = sample_polyline(self.waypoints, SAMPLE_STEP)
        return self._samples


def _cmp_num(a: float, b: float, descending: bool) -> int:
    """-1 if a ranks before b, 1 if after, 0 if tied within TIE."""
    if a == b or (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= TIE):
        return 0
    better = a > b if descending else a < b
    return -1 if better else 1


def compare(a: Route, b: Route, preference: str) -> int:
    if preference == "clearance":
        keys = ((a.min_clearance, b.min_clearance, True), (a.length, b.length, False))
    else:
        keys = ((a.length, b.length, False), (a.min_clearance, b.min_clearance, True))
    for x, y, desc in keys:
        r = _cmp_num(x, y, desc)
        if r:
            return r
    if len(a.waypoints) != len(b.waypoints):
        return -1 if len(a.waypoints) < len(b.waypoints) else 1
    wa = [tuple(p) for p in a.waypoints]
    wb = [tuple(p) for p in b.waypoints]
    return (wa > wb) - (wa < wb)


def rank(routes: Sequence[Route], preference: str) -> list[Route]:
    return sorted(routes, key=cmp_to_key(lambda a, b: compare(a, b, preference)))


def separation(a: Route, b: Route) -> float:
    """Largest distance from a sample of `a` to the polyline of `b`."""
    return float(points_to_polyline_distance(a.samples(), b.waypoints).max())


def is_distinct(a: Route, b: Route, threshold: float = DISTINCT_RULE) -> bool:
    """True when each route has a point at least `threshold` from the other route."""
    return separation(a, b) >= threshold and separation(b, a) >= threshold


def is_duplicate(a: Route, b: Route, tol: float) -> bool:
    """Same route for practical purposes: every point of each is within tol of the other."""
    return separation(a, b) < tol and separation(b, a) < tol


def select_distinct(routes: Sequence[Route], preference: str, n: int = 3,
                    threshold: float = DISTINCT_TARGET) -> list[Route]:
    """Greedy: walk the ranked list, keep a route if distinct from all kept so far."""
    chosen: list[Route] = []
    for r in rank(routes, preference):
        if all(is_distinct(r, c, threshold) for c in chosen):
            chosen.append(r)
            if len(chosen) == n:
                break
    return chosen
