"""Exact geometry for points, segments and axis-aligned boxes.

Signed distance to a box [lo, hi]:
    q = max(lo - p, p - hi)                 (per axis)
    sd = |max(q, 0)| + min(max_axis(q), 0)
Outside the box this is the Euclidean distance; on or inside the box it is <= 0
(minus the depth to the nearest face). It is a convex function of p, so along a
segment a + t(b - a) it is convex in t, and ternary search finds its minimum.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from .scene import Box, Vec3

TERNARY_ITERS = 100       # (2/3)^100 ~ 2.5e-18 of the segment length
TERNARY_ITERS_FAST = 64   # (2/3)^64 ~ 5e-12; used for bulk edge checks in the planner


def signed_box_distance(p: Sequence[float], box: Box) -> float:
    q = [max(box.min[i] - p[i], p[i] - box.max[i]) for i in range(3)]
    outside = math.sqrt(sum(max(v, 0.0) ** 2 for v in q))
    return outside + min(max(q), 0.0)


def _lerp(a: Sequence[float], b: Sequence[float], t: float) -> Vec3:
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))


def segment_box_distance(a: Sequence[float], b: Sequence[float], box: Box,
                         iters: int = TERNARY_ITERS) -> float:
    """Exact minimum signed distance from segment ab to the box (ternary search)."""
    lo, hi = 0.0, 1.0
    f = lambda t: signed_box_distance(_lerp(a, b, t), box)  # noqa: E731
    for _ in range(iters):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if f(m1) <= f(m2):
            hi = m2   # a minimiser lies in [lo, m2]
        else:
            lo = m1   # a minimiser lies in [m1, hi]
    return min(f(0.0), f(1.0), f((lo + hi) / 2.0))


def segment_min_distance(a: Sequence[float], b: Sequence[float],
                         boxes: Iterable[Box]) -> float:
    """Minimum signed distance from segment ab to any box; inf if there are none."""
    return min((segment_box_distance(a, b, bx) for bx in boxes), default=math.inf)


# ---------- vectorised version for bulk checks ----------

def boxes_to_arrays(boxes: Sequence[Box]) -> tuple[np.ndarray, np.ndarray]:
    lo = np.array([b.min for b in boxes], dtype=float).reshape(-1, 3)
    hi = np.array([b.max for b in boxes], dtype=float).reshape(-1, 3)
    return lo, hi


def points_signed_distance(P: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """P: (..., 3) -> (..., m) signed distance to each of m boxes."""
    P = P[..., None, :]
    q = np.maximum(lo - P, P - hi)                      # (..., m, 3)
    outside = np.sqrt(np.sum(np.maximum(q, 0.0) ** 2, axis=-1))
    return outside + np.minimum(q.max(axis=-1), 0.0)


def segments_min_distance(A: np.ndarray, B: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                          iters: int = TERNARY_ITERS_FAST) -> np.ndarray:
    """Vectorised ternary search. A, B: (n, 3). Returns (n,) min over all boxes.
    Dense (n, m) version; the planner uses segments_clear, which is tested equal to it."""
    n = A.shape[0]
    if lo.shape[0] == 0:
        return np.full(n, np.inf)
    D = (B - A)[:, None, :]                              # (n, 1, 3)
    A3 = A[:, None, :]
    m = lo.shape[0]
    tl = np.zeros((n, m))
    th = np.ones((n, m))

    def f(t: np.ndarray) -> np.ndarray:
        P = A3 + t[..., None] * D                         # (n, m, 3)
        q = np.maximum(lo[None] - P, P - hi[None])
        return np.sqrt(np.sum(np.maximum(q, 0.0) ** 2, axis=-1)) + np.minimum(q.max(axis=-1), 0.0)

    for _ in range(iters):
        m1 = tl + (th - tl) / 3.0
        m2 = th - (th - tl) / 3.0
        left = f(m1) <= f(m2)
        th = np.where(left, m2, th)
        tl = np.where(left, tl, m1)
    best = np.minimum(np.minimum(f(np.zeros((n, m))), f(np.ones((n, m)))), f((tl + th) / 2.0))
    return best.min(axis=1)


def pair_segment_box_distance(A: np.ndarray, B: np.ndarray, LO: np.ndarray, HI: np.ndarray,
                              iters: int = TERNARY_ITERS_FAST) -> np.ndarray:
    """Exact signed distance for p (segment, box) pairs: A, B, LO, HI all (p, 3)."""
    D = B - A
    tl = np.zeros(len(A))
    th = np.ones(len(A))

    def f(t: np.ndarray) -> np.ndarray:
        P = A + t[:, None] * D
        q = np.maximum(LO - P, P - HI)
        return np.sqrt(np.sum(np.maximum(q, 0.0) ** 2, axis=-1)) + np.minimum(q.max(axis=-1), 0.0)

    for _ in range(iters):
        m1 = tl + (th - tl) / 3.0
        m2 = th - (th - tl) / 3.0
        left = f(m1) <= f(m2)
        th = np.where(left, m2, th)
        tl = np.where(left, tl, m1)
    return np.minimum(np.minimum(f(np.zeros(len(A))), f(np.ones(len(A)))), f((tl + th) / 2.0))


def segments_clear(A: np.ndarray, B: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                   threshold: float, chunk: int = 20_000) -> np.ndarray:
    """(n,) True where segment AB keeps >= threshold from every box.

    Cheap pre-filter first: the distance between the segment's bounding box and an
    obstacle is a lower bound on the true distance, so pairs that are clearly far
    apart skip the exact ternary search. Only nearby (segment, box) pairs run it.
    """
    n = len(A)
    ok = np.ones(n, dtype=bool)
    if lo.shape[0] == 0 or n == 0:
        return ok
    for s in range(0, n, chunk):
        a, b = A[s:s + chunk], B[s:s + chunk]
        smin, smax = np.minimum(a, b), np.maximum(a, b)
        gap = np.maximum(np.maximum(lo[None] - smax[:, None], smin[:, None] - hi[None]), 0.0)
        lower = np.sqrt((gap ** 2).sum(-1))                     # (c, m) lower bounds
        # The bound is never negative, so when the bounding boxes overlap (lower == 0) the
        # segment may pass through the box: always run the exact check then. This matters
        # when threshold <= 0 (clearance 0), where `lower < threshold` alone is never true.
        seg_idx, box_idx = np.nonzero((lower < threshold) | (lower <= 0.0))
        if len(seg_idx):
            d = pair_segment_box_distance(a[seg_idx], b[seg_idx], lo[box_idx], hi[box_idx])
            bad = seg_idx[d < threshold]
            ok[s + np.unique(bad)] = False
    return ok


# ---------- polylines ----------

def dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def polyline_length(points: Sequence[Sequence[float]]) -> float:
    return sum(dist(points[i], points[i + 1]) for i in range(len(points) - 1))


def sample_polyline(points: Sequence[Sequence[float]], step: float = 0.02) -> np.ndarray:
    """Every vertex plus points at most `step` apart along each segment."""
    pts = np.asarray(points, dtype=float)
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, math.ceil(np.linalg.norm(b - a) / step))
        t = np.arange(1, k + 1)[:, None] / k
        out.append(a + t * (b - a))
    return np.vstack(out)


def points_to_polyline_distance(P: np.ndarray, points: Sequence[Sequence[float]]) -> np.ndarray:
    """Distance from each point in P (k, 3) to the polyline (exact, per segment)."""
    poly = np.asarray(points, dtype=float)
    A, B = poly[:-1], poly[1:]
    AB = B - A                                            # (s, 3)
    denom = np.maximum(np.sum(AB * AB, axis=1), 1e-300)
    AP = P[:, None, :] - A[None]                           # (k, s, 3)
    t = np.clip(np.sum(AP * AB[None], axis=2) / denom, 0.0, 1.0)
    closest = A[None] + t[..., None] * AB[None]
    return np.sqrt(np.sum((P[:, None, :] - closest) ** 2, axis=2)).min(axis=1)
