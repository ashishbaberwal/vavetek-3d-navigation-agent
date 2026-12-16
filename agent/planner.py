"""Deterministic route generation.

Pipeline (shared by every strategy):
  1. Try the straight line start -> goal.
  2. Per axis, collect "interesting" coordinates: start/goal, the allowed-box limits,
     each obstacle face pushed out by the node clearance (and by clearance/sqrt(2),
     which puts nodes on the rounded clearance zone around box edges), plus midpoints
     (dense_grid adds an even grid). The product is capped at MAX_LATTICE points: with
     many obstacles, midpoints, grid and corner values are dropped first, then thinned.
  3. Candidate nodes = Cartesian product, minus nodes too close to an obstacle.
  4. Edges = straight segments whose minimum distance (ternary search on a convex
     function) is >= the node clearance: all pairs for small graphs, otherwise each
     node's 32 nearest neighbours, plus start/goal to every node.
  5. Dijkstra for the shortest path; greedy shortcut smoothing.
  6. Alternatives: penalise edges near routes already found and run again.
  7. Every path is validated against the real constraints before it becomes a Route.

One call to `generate` = one planning attempt.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from itertools import product
from typing import Sequence

import numpy as np

from .geometry import (
    boxes_to_arrays, points_signed_distance, points_to_polyline_distance,
    segments_clear, signed_box_distance,
)
from .ranking import DISTINCT_TARGET, Route, is_distinct, is_duplicate
from .scene import EPS, Constraints, allowed_box
from .validator import validate_route

STRATEGIES = ("corner_graph", "dense_grid", "wide_clearance")
ALL_PAIRS_MAX = 400
KNN = 32
DENSE_MAX_NODES = 4000
MAX_LATTICE = 6000       # cap on lattice points per graph, so many-obstacle scenes stay fast
ALTERNATIVES = 5
DUPLICATE_SEP = 0.1      # closer than this both ways = same route


@dataclass
class Rejected:
    waypoints: list[tuple[float, float, float]]
    failed_checks: list[str]
    structural_errors: list[str] = field(default_factory=list)
    strategy: str = ""


@dataclass
class Candidate:
    """Every path the generator produced, with its validation outcome (for logging)."""
    strategy: str
    waypoints: list[tuple[float, float, float]]
    valid: bool
    failed_checks: list[str]
    length: float
    min_clearance: float
    note: str = ""


@dataclass
class GenerationResult:
    strategy: str
    routes: list[Route] = field(default_factory=list)          # validated, new
    rejected: list[Rejected] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)  # every validation outcome
    info: dict = field(default_factory=dict)


# ---------------- nodes ----------------

def _uniq(values: Sequence[float], lo: float, hi: float) -> list[float]:
    out = sorted({round(v, 6) for v in values if lo - EPS <= v <= hi + EPS})
    return [min(max(v, lo), hi) for v in out]


def _thin(values: list[float], keep: set[float], limit: int) -> list[float]:
    """Keep the `keep` values, then fill evenly from the rest, up to `limit` values."""
    if len(values) <= limit:
        return values
    must = [v for v in values if v in keep]
    rest = [v for v in values if v not in keep]
    room = max(0, limit - len(must))
    if room and rest:
        idx = np.linspace(0, len(rest) - 1, min(room, len(rest))).round().astype(int)
        must += [rest[i] for i in sorted(set(idx.tolist()))]
    if len(must) > limit:                       # still too many: keep evenly spaced essentials
        core = [v for v in must if v in keep]
        idx = np.linspace(0, len(core) - 1, limit).round().astype(int)
        must = [core[i] for i in sorted(set(idx.tolist()))]
    return sorted(set(must))


def axis_values(c: Constraints, c_node: float, midpoints: bool = True,
                grid_steps: int = 0, max_lattice: int = MAX_LATTICE) -> list[list[float]]:
    """Per-axis candidate coordinates. If their product would exceed max_lattice,
    midpoints go first, then the corner (c/sqrt(2)) values, then evenly thinned faces.
    Start, goal and the allowed-box limits are always kept."""
    lo, hi = allowed_box(c)
    levels: list[list[list[float]]] = []        # per axis: [essential, faces, corners, grid, mids]
    for i in range(3):
        essential = _uniq([c.start[i], c.goal[i], lo[i], hi[i]], lo[i], hi[i])
        faces, corners = [], []
        for b in c.obstacles:
            if c_node > 0:
                faces += [b.min[i] - c_node, b.max[i] + c_node]
                d = c_node / math.sqrt(2)
                corners += [b.min[i] - d, b.max[i] + d]
            else:
                faces += [b.min[i], b.max[i]]
        grid = list(np.linspace(lo[i], hi[i], grid_steps + 1)) if grid_steps > 0 and hi[i] > lo[i] else []
        base = _uniq(essential + faces + corners + grid, lo[i], hi[i])
        mids = [(a + b) / 2 for a, b in zip(base[:-1], base[1:])] if midpoints else []
        levels.append([essential, _uniq(faces, lo[i], hi[i]), _uniq(corners, lo[i], hi[i]),
                       _uniq(grid, lo[i], hi[i]), _uniq(mids, lo[i], hi[i])])

    def build(n_levels: int) -> list[list[float]]:
        return [_uniq([v for lvl in lv[:n_levels] for v in lvl], -math.inf, math.inf) for lv in levels]

    for n_levels in (5, 4, 3, 2):               # drop mids, then grid, then corners
        axes = build(n_levels)
        if math.prod(len(a) for a in axes) <= max_lattice:
            return axes
    per_axis = max(4, int(round(max_lattice ** (1 / 3))))
    return [_thin(a, set(round(v, 6) for v in lv[0]), per_axis) for a, lv in zip(axes, levels)]


def build_nodes(c: Constraints, axes: list[list[float]], c_node: float) -> np.ndarray:
    """Rows 0 and 1 are start and goal; the rest are valid lattice nodes."""
    pts = np.array(list(product(*axes)), dtype=float).reshape(-1, 3)
    if c.obstacles and len(pts):
        lo, hi = boxes_to_arrays(c.obstacles)
        keep = np.ones(len(pts), dtype=bool)
        for s in range(0, len(pts), 4096):      # chunked: memory stays small with many boxes
            d = points_signed_distance(pts[s:s + 4096], lo, hi).min(axis=1)
            keep[s:s + 4096] = d >= c_node - EPS
        pts = pts[keep]
    s, g = np.array(c.start, float), np.array(c.goal, float)
    not_sg = (np.abs(pts - s).max(axis=1) > EPS) & (np.abs(pts - g).max(axis=1) > EPS)
    return np.vstack([s, g, pts[not_sg]])


# ---------------- graph ----------------

@dataclass
class Graph:
    nodes: np.ndarray
    ei: np.ndarray          # edge endpoints (undirected)
    ej: np.ndarray
    w: np.ndarray           # Euclidean lengths
    adj: list[list[int]]    # node -> list of edge indices


def _candidate_pairs(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(nodes)
    if n <= ALL_PAIRS_MAX:
        i, j = np.triu_indices(n, 1)
        return i, j
    k = min(KNN, n - 1)
    pairs = set()
    for start in range(0, n, 512):
        block = nodes[start:start + 512]
        d2 = ((block[:, None, :] - nodes[None]) ** 2).sum(-1)
        d2[np.arange(len(block)), np.arange(start, start + len(block))] = np.inf
        nn = np.argpartition(d2, k, axis=1)[:, :k]
        for r, row in enumerate(nn):
            a = start + r
            for b in row:
                pairs.add((a, int(b)) if a < b else (int(b), a))
    # start and goal also connect to every node they can see in a straight line,
    # which helps long straight legs without a huge graph.
    for s in (0, 1):
        for b in range(n):
            if b != s:
                pairs.add((min(s, b), max(s, b)))
    arr = np.array(sorted(pairs), dtype=int)
    return arr[:, 0], arr[:, 1]


def segments_ok(A: np.ndarray, B: np.ndarray, c: Constraints, c_node: float) -> np.ndarray:
    if not c.obstacles:
        return np.ones(len(A), dtype=bool)
    lo, hi = boxes_to_arrays(c.obstacles)
    return segments_clear(A, B, lo, hi, c_node - EPS)


def build_graph(c: Constraints, nodes: np.ndarray, c_node: float) -> Graph:
    i, j = _candidate_pairs(nodes)
    ok = segments_ok(nodes[i], nodes[j], c, c_node)
    i, j = i[ok], j[ok]
    w = np.linalg.norm(nodes[i] - nodes[j], axis=1)
    adj: list[list[int]] = [[] for _ in range(len(nodes))]
    for e, (a, b) in enumerate(zip(i.tolist(), j.tolist())):
        adj[a].append(e)
        adj[b].append(e)
    return Graph(nodes, i, j, w, adj)


def dijkstra(g: Graph, weights: np.ndarray, src: int = 0, dst: int = 1) -> list[int] | None:
    n = len(g.nodes)
    dist = [math.inf] * n
    prev = [-1] * n
    dist[src] = 0.0
    heap = [(0.0, src)]
    ei, ej = g.ei.tolist(), g.ej.tolist()
    wl = weights.tolist()
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u == dst:
            break
        for e in g.adj[u]:
            v = ej[e] if ei[e] == u else ei[e]
            nd = d + wl[e]
            if nd < dist[v] - 1e-12 or (abs(nd - dist[v]) <= 1e-12 and u < prev[v]):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    if math.isinf(dist[dst]):
        return None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    return path[::-1]


def connected(g: Graph, src: int = 0, dst: int = 1) -> bool:
    seen = {src}
    stack = [src]
    while stack:
        u = stack.pop()
        if u == dst:
            return True
        for e in g.adj[u]:
            v = int(g.ej[e] if g.ei[e] == u else g.ei[e])
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False


def smooth(points: np.ndarray, c: Constraints, c_node: float,
           max_dev: float | None = None) -> np.ndarray:
    """Greedy shortcut: from each kept point jump to the farthest point it can see.
    With max_dev, a shortcut is taken only if every skipped point stays within max_dev
    of the new segment, so the route keeps its shape (used to keep alternatives apart)."""
    out = [0]
    i = 0
    n = len(points)
    while i < n - 1:
        js = np.arange(n - 1, i, -1)
        ok = segments_ok(np.repeat(points[i:i + 1], len(js), 0), points[js], c, c_node)
        if max_dev is not None:
            for t, j in enumerate(js):
                if ok[t] and j > i + 1:
                    d = points_to_polyline_distance(points[i + 1:j], [points[i], points[j]])
                    ok[t] = bool(d.max() <= max_dev)
        j = int(js[np.argmax(ok)]) if ok.any() else i + 1
        out.append(j)
        i = j
    return points[out]


def smooth_keep_distinct(raw: np.ndarray, c: Constraints, c_node: float,
                         others: Sequence[Route]) -> np.ndarray:
    """Full smoothing, unless it collapses the path onto a route we already have."""
    def distinct_from_all(pts):
        r = Route([tuple(p) for p in pts], 0.0, 0.0)
        return all(is_distinct(r, o, DISTINCT_TARGET) for o in others)

    full = smooth(raw, c, c_node)
    if not others or distinct_from_all(full) or not distinct_from_all(raw):
        return full
    for dev in (1.0, 0.5, 0.25):
        pts = smooth(raw, c, c_node, max_dev=dev)
        if distinct_from_all(pts):
            return pts
    return raw


def _penalised(g: Graph, routes: Sequence[Route], lam: float) -> np.ndarray:
    w = g.w.copy()
    if not routes or len(w) == 0:
        return w
    # Probe the edge midpoint only: every edge that touches start or goal has an endpoint
    # on every route, so probing endpoints would penalise all alternatives equally.
    mid = (g.nodes[g.ei] + g.nodes[g.ej]) / 2
    for r in routes:
        near = points_to_polyline_distance(mid, r.waypoints) < DISTINCT_TARGET
        w = np.where(near, w * (1.0 + lam), w)
    return w


# ---------------- validation of produced paths ----------------

def _as_waypoints(points: np.ndarray, c: Constraints) -> list[tuple[float, float, float]]:
    wps = [tuple(round(float(v), 6) for v in p) for p in points]
    wps[0], wps[-1] = tuple(c.start), tuple(c.goal)   # exact start and goal
    return wps


def _accept(res: GenerationResult, wps, c: Constraints, pool: list[Route], note: str) -> Route | None:
    rep = validate_route(wps, c)
    res.candidates.append(Candidate(res.strategy, wps, rep.valid, rep.failed_checks + rep.structural_errors,
                                    rep.length, rep.min_clearance, note))
    if not rep.valid:
        res.rejected.append(Rejected(wps, rep.failed_checks, rep.structural_errors, res.strategy))
        return None
    route = Route(wps, rep.length, rep.min_clearance, res.strategy)
    if any(is_duplicate(route, p, DUPLICATE_SEP) for p in pool):
        res.candidates[-1].note += " duplicate"
        return None
    res.routes.append(route)
    pool.append(route)
    return route


def _alternatives(res, g: Graph, c, c_node, pool, lam, note) -> None:
    found_here: list[Route] = []
    penalty_set = list(pool)
    for k in range(ALTERNATIVES):
        w = _penalised(g, penalty_set, lam)
        path = dijkstra(g, w)
        if path is None:
            res.info.setdefault("no_path", True)
            return
        pts = smooth_keep_distinct(g.nodes[path], c, c_node, pool)
        wps = _as_waypoints(pts, c)
        r = _accept(res, wps, c, pool, f"{note} alt{k}")
        probe = r or Route(wps, 0.0, 0.0)
        penalty_set.append(probe)
        if r:
            found_here.append(r)


# ---------------- strategies ----------------

def _direct(res: GenerationResult, c: Constraints, pool: list[Route]) -> None:
    _accept(res, [tuple(c.start), tuple(c.goal)], c, pool, "direct")


def _corner_graph(res, c, call_index, pool):
    axes = axis_values(c, c.clearance)
    g = build_graph(c, build_nodes(c, axes, c.clearance), c.clearance)
    res.info.update(nodes=len(g.nodes), edges=len(g.w))
    _alternatives(res, g, c, c.clearance, pool, lam=4.0 * (1 + call_index), note="corner")


def _dense_grid(res, c, call_index, pool):
    steps = 8 + 4 * call_index
    while True:
        axes = axis_values(c, c.clearance, midpoints=False, grid_steps=steps,
                           max_lattice=DENSE_MAX_NODES)
        if math.prod(len(a) for a in axes) <= DENSE_MAX_NODES or steps <= 2:
            break
        steps -= 1
    g = build_graph(c, build_nodes(c, axes, c.clearance), c.clearance)
    res.info.update(nodes=len(g.nodes), edges=len(g.w), grid_steps=steps)
    _alternatives(res, g, c, c.clearance, pool, lam=3.0 * (1 + call_index), note=f"grid{steps}")


def _point_clearance(p, c: Constraints) -> float:
    return min((signed_box_distance(p, b) for b in c.obstacles), default=math.inf)


def _wide_clearance(res, c, call_index, pool):
    if not c.obstacles:
        res.info["note"] = "no obstacles: clearance is unbounded"
        return
    lo_c = c.clearance
    hi_c = min(_point_clearance(c.start, c), _point_clearance(c.goal, c))
    blo, bhi = allowed_box(c)
    hi_c = min(hi_c, max(bhi[i] - blo[i] for i in range(3)) / 2)
    if hi_c < lo_c - EPS:
        res.info["note"] = "start or goal is closer to an obstacle than the clearance"
        return

    def has_path(cl: float) -> bool:
        axes = axis_values(c, cl, midpoints=False, max_lattice=MAX_LATTICE // 2)
        return connected(build_graph(c, build_nodes(c, axes, cl), cl))

    if not has_path(lo_c):
        res.info["note"] = "no path at the required clearance"
        return
    best = lo_c
    a, b = lo_c, hi_c
    if has_path(b):
        best = b
    else:
        for _ in range(10):
            mid = (a + b) / 2
            if has_path(mid):
                best, a = mid, mid
            else:
                b = mid
    res.info["best_clearance_level"] = round(best, 4)
    shift = 0.1 * call_index
    fractions = [1.0, 0.75 - shift, 0.5 - shift]
    levels = []
    for f in fractions:
        lvl = max(lo_c, best * max(f, 0.0))
        if all(abs(lvl - x) > 1e-3 for x in levels):
            levels.append(lvl)
    for lvl in levels:
        axes = axis_values(c, lvl)
        g = build_graph(c, build_nodes(c, axes, lvl), lvl)
        path = dijkstra(g, g.w)
        if path is None:
            continue
        pts = smooth(g.nodes[path], c, lvl)
        _accept(res, _as_waypoints(pts, c), c, pool, f"level={lvl:.3f}")


def generate(strategy: str, c: Constraints, call_index: int = 0,
             existing: Sequence[Route] = ()) -> GenerationResult:
    """Run one strategy. Every returned route has passed validate_route."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    res = GenerationResult(strategy)
    pool = list(existing)
    _direct(res, c, pool)
    {"corner_graph": _corner_graph, "dense_grid": _dense_grid,
     "wide_clearance": _wide_clearance}[strategy](res, c, call_index, pool)
    return res
