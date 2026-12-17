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
    """Cell boundaries for one axis: the breakpoints, with long intervals split so cells
    are at most MAX_CELL long, never more than MAX_CELLS_PER_AXIS cells in total.
    Any rectilinear grid keeps the proof sound; finer grids just prove more."""
    vals = sorted({round(v, 9) for v in [lo, hi, *extra] if lo <= v <= hi})
    if len(vals) == 1:
        return np.array(vals * 2, dtype=float)          # degenerate (flat) axis
    if len(vals) - 1 > MAX_CELLS_PER_AXIS:               # too many breakpoints: keep an even subset
        idx = np.linspace(0, len(vals) - 1, MAX_CELLS_PER_AXIS + 1).round().astype(int)
        vals = [vals[i] for i in sorted(set(idx.tolist()))]
    budget = MAX_CELLS_PER_AXIS - (len(vals) - 1)        # extra splits we can still afford
    gaps = np.diff(vals)
    # Always split at least in two (when the budget allows): an interval whose ends sit
    # exactly on two different boxes' clearance limits would otherwise never be blocked.
    wanted = np.maximum(2, np.ceil(gaps / MAX_CELL - 1e-9)).astype(int) - 1
    if wanted.sum() > budget:
        wanted = np.floor(wanted * (budget / wanted.sum())).astype(int)
    edges = [vals[0]]
    for a, b, k in zip(vals[:-1], vals[1:], wanted):
        edges += list(np.linspace(a, b, int(k) + 2)[1:])
    return np.array(edges)


def _wall_proof(c: Constraints) -> Proof | None:
    if not c.obstacles:
        return None
    # The validator accepts points up to EPS outside the bounds and above the altitude cap,
    # so the proof must search that band too: grow the allowed box by EPS on every side.
    # A larger search region can only make the proof more cautious, never wrong.
    lo0, hi0 = allowed_box(c)
    blo = tuple(v - EPS for v in lo0)
    bhi = tuple(v + EPS for v in hi0)
    cl = c.clearance
    edges = []
    for i in range(3):
        extra = []
        for b in c.obstacles:
            extra += [b.min[i], b.max[i], b.min[i] - cl, b.max[i] + cl]
        edges.append(_axis_edges(blo[i], bhi[i], extra))
    nx, ny, nz = (len(e) - 1 for e in edges)

    # Signed distance at every grid corner, one box at a time (memory stays O(grid)).
    gx, gy, gz = np.meshgrid(*edges, indexing="ij")
    corners = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)      # ((nx+1)(ny+1)(nz+1), 3)
    lo, hi = boxes_to_arrays(c.obstacles)
    blocked = np.zeros((nx, ny, nz), dtype=bool)
    blocker = np.full((nx, ny, nz), -1, dtype=int)                 # one box that blocks the cell
    for k in range(len(c.obstacles)):
        close = (points_signed_distance(corners, lo[k:k + 1], hi[k:k + 1])[:, 0]
                 < cl - EPS).reshape(nx + 1, ny + 1, nz + 1)
        # Cell blocked by box k when all 8 corners are close to box k.
        by_k = np.ones((nx, ny, nz), dtype=bool)
        for dx, dy, dz in product((0, 1), repeat=3):
            by_k &= close[dx:dx + nx, dy:dy + ny, dz:dz + nz]
        blocker[by_k & ~blocked] = k
        blocked |= by_k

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
                frontier_boxes.add(int(blocker[n]))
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


def start_goal_problems(c: Constraints) -> list[str]:
    """Constraints broken by the start or goal point itself (empty when both are fine)."""
    return _point_problems("start", c.start, c) + _point_problems("goal", c.goal, c)


def prove_infeasible(c: Constraints) -> Proof | None:
    """A Proof when no valid route can exist; None means 'unknown'."""
    problems = start_goal_problems(c)
    if problems:
        return Proof("START_OR_GOAL_INVALID", "; ".join(problems) + ".")
    straight = dist(c.start, c.goal)
    if straight > c.max_distance + EPS:
        return Proof("DISTANCE_LIMIT",
                     f"The straight-line distance from start to goal is {straight:.3f} m, more than "
                     f"the {c.max_distance:g} m limit, and no route can be shorter than a straight line.")
    return _wall_proof(c)
