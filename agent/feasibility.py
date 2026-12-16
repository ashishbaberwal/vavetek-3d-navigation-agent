"""Infeasibility proofs. Return a Proof only when no valid route can exist.

Checks, in order:
  1. START_OR_GOAL_INVALID: start or goal breaks bounds, altitude or clearance.
  2. DISTANCE_LIMIT: the straight line already exceeds max_distance.
  3. WALL_SEPARATES_START_GOAL: on a conservative cell grid, start and goal are
     not connected. A cell is "blocked" only when, for one box, all 8 corners are
     closer than the clearance. The signed distance is convex, so its maximum over
     a cell is at a corner; a blocked cell therefore contains no valid point at all.
     Any valid route is a continuous curve of valid points, so it would pass through
     a chain of free cells that share points. If BFS over free cells (26-neighbour)
     cannot reach the goal, no valid route exists.
The method is conservative: it can miss some separations (then we report not_found),
but it never claims infeasible for a scene that has a route.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from itertools import product

import numpy as np

from .geometry import boxes_to_arrays, dist, points_signed_distance, signed_box_distance
from .scene import EPS, Constraints, allowed_box

MAX_CELL = 0.5
MAX_CELLS_PER_AXIS = 64


@dataclass
class Proof:
    code: str
    reason: str


def _fmt(p) -> str:
    return "(" + ", ".join(f"{v:g}" for v in p) + ")"


def _point_problems(name: str, p, c: Constraints) -> list[str]:
    lo, hi = c.bounds_min, c.bounds_max
    out = []
    if not all(lo[i] - EPS <= p[i] <= hi[i] + EPS for i in range(3)):
        out.append(f"{name} {_fmt(p)} is outside the bounds {_fmt(lo)}-{_fmt(hi)}")
    if p[2] > c.max_altitude + EPS:
        out.append(f"{name} {_fmt(p)} is above the altitude cap of {c.max_altitude:g} m")
    for b in c.obstacles:
        d = signed_box_distance(p, b)
        if d < c.clearance - EPS:
            out.append(f"{name} {_fmt(p)} is {max(d, 0):.3f} m from obstacle {b.id}, "
                       f"below the required clearance of {c.clearance:g} m")
    return out


def _axis_edges(lo: float, hi: float, extra: list[float]) -> np.ndarray:
    vals = sorted({round(v, 9) for v in [lo, hi, *extra] if lo <= v <= hi})
    if len(vals) == 1:
        return np.array(vals * 2, dtype=float)          # degenerate (flat) axis
    edges = [vals[0]]
    for a, b in zip(vals[:-1], vals[1:]):
        # Always split at least in two: an interval whose ends sit exactly on two
        # different boxes' clearance limits would otherwise never be blocked by one box.
        k = max(2, math.ceil((b - a) / MAX_CELL - 1e-9))
        edges += list(np.linspace(a, b, k + 1)[1:])
    edges = np.array(edges)
    while len(edges) - 1 > MAX_CELLS_PER_AXIS:          # keep cost bounded: drop every other split
        keep = set(np.round(vals, 9))
        nxt = [edges[0]]
        for i, e in enumerate(edges[1:], 1):
            if round(e, 9) in keep or i % 2 == 0:
                nxt.append(e)
        if len(nxt) == len(edges):
            break
        edges = np.array(nxt)
    return edges


def _wall_proof(c: Constraints) -> Proof | None:
    if not c.obstacles:
        return None
    blo, bhi = allowed_box(c)
    cl = c.clearance
    edges = []
    for i in range(3):
        extra = []
        for b in c.obstacles:
            extra += [b.min[i], b.max[i], b.min[i] - cl, b.max[i] + cl]
        edges.append(_axis_edges(blo[i], bhi[i], extra))
    nx, ny, nz = (len(e) - 1 for e in edges)

    # Signed distance at every grid corner, per box.
    gx, gy, gz = np.meshgrid(*edges, indexing="ij")
    corners = np.stack([gx, gy, gz], axis=-1)                      # (nx+1, ny+1, nz+1, 3)
    lo, hi = boxes_to_arrays(c.obstacles)
    sd = points_signed_distance(corners.reshape(-1, 3), lo, hi).reshape(nx + 1, ny + 1, nz + 1, -1)
    close = sd < cl - EPS
    # Cell blocked by box k when all 8 corners are close to box k.
    blocked_by = np.ones((nx, ny, nz, close.shape[-1]), dtype=bool)
    for dx, dy, dz in product((0, 1), repeat=3):
        blocked_by &= close[dx:dx + nx, dy:dy + ny, dz:dz + nz]
    blocked = blocked_by.any(axis=-1)

    def cells_containing(p) -> list[tuple[int, int, int]]:
        idx = []
        for i in range(3):
            e = edges[i]
            hits = [k for k in range(len(e) - 1) if e[k] - EPS <= p[i] <= e[k + 1] + EPS]
            idx.append(hits)
        return list(product(*idx))

    start_cells = [t for t in cells_containing(c.start) if not blocked[t]]
    goal_cells = {t for t in cells_containing(c.goal) if not blocked[t]}
    if not start_cells or not goal_cells:
        return None   # covered by START_OR_GOAL_INVALID; do not claim more here
    seen = np.zeros(blocked.shape, dtype=bool)
    q = deque(start_cells)
    for t in start_cells:
        seen[t] = True
    frontier_boxes: set[int] = set()
    shape = blocked.shape
    while q:
        x, y, z = q.popleft()
        if (x, y, z) in goal_cells:
            return None
        for dx, dy, dz in product((-1, 0, 1), repeat=3):
            n = (x + dx, y + dy, z + dz)
            if not all(0 <= n[i] < shape[i] for i in range(3)) or seen[n]:
                continue
            if blocked[n]:
                frontier_boxes.update(np.nonzero(blocked_by[n])[0].tolist())
                continue
            seen[n] = True
            q.append(n)
    names = [c.obstacles[k].id for k in sorted(frontier_boxes)]
    span = ", ".join(f"{b.id} {_fmt(b.min)}-{_fmt(b.max)}"
                     for b in c.obstacles if b.id in names)
    return Proof(
        "WALL_SEPARATES_START_GOAL",
        f"Obstacle(s) {', '.join(names)} inflated by the {cl:g} m clearance cut the whole "
        f"allowed space {_fmt(blo)}-{_fmt(bhi)} between start {_fmt(c.start)} and goal "
        f"{_fmt(c.goal)} ({span}). On a {nx}x{ny}x{nz} cell grid where a cell is blocked only "
        f"if every point of it is closer than the clearance to one box, no chain of free "
        f"cells connects start to goal, so no valid route exists.",
    )


def prove_infeasible(c: Constraints) -> Proof | None:
    """A Proof when no valid route can exist; None means 'unknown'."""
    problems = _point_problems("start", c.start, c) + _point_problems("goal", c.goal, c)
    if problems:
        return Proof("START_OR_GOAL_INVALID", "; ".join(problems) + ".")
    straight = dist(c.start, c.goal)
    if straight > c.max_distance + EPS:
        return Proof("DISTANCE_LIMIT",
                     f"The straight-line distance from start to goal is {straight:.3f} m, more than "
                     f"the {c.max_distance:g} m limit, and no route can be shorter than a straight line.")
    return _wall_proof(c)
