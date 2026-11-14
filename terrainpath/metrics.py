"""Pure path metrics (implementation.md 7.10). Polylines are ``[n, 2]`` ``(x, y)`` metres in the
frame of the grid passed in (A18). Every tuning value is a parameter."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import map_coordinates

from terrainpath.expert import is_clear, path_length, resample_route, route_cost

__all__ = [
    "path_length", "is_valid", "cost_ratio", "max_curvature", "slope_along",
    "mean_path_distance", "count_distinct",
]


def _poly(p) -> np.ndarray:
    return np.asarray(p, dtype=np.float64).reshape(-1, 2)


def is_valid(polyline, blocked_inflated, cell_size: float, sample_frac: float) -> bool:
    """True when no sample (every ``sample_frac`` cells, vertices included) lies in the
    inflated blocked mask or outside the grid."""
    blocked = np.asarray(blocked_inflated, dtype=bool)
    grid = np.where(blocked, np.inf, 1.0)
    p = _poly(polyline)
    if len(p) == 0:
        return True
    return is_clear(grid, p, cell_size, sample_frac)


def cost_ratio(path, expert_path, cost, cell_size: float, sample_frac: float) -> float:
    """``route_cost(path) / route_cost(expert_path)`` on the same grid.

    ``inf`` if ``path`` is blocked (infinite cost); ``nan`` if the expert path cost is 0 or
    infinite (ratio undefined)."""
    ce = route_cost(cost, expert_path, cell_size, sample_frac)
    if not math.isfinite(ce) or ce == 0.0:
        return math.nan
    cp = route_cost(cost, path, cell_size, sample_frac)
    if not math.isfinite(cp):
        return math.inf
    return cp / ce


def max_curvature(polyline, n_points: int) -> float:
    """Max curvature (1/m) over consecutive triples of ``n_points`` arc-length-resampled
    points, using the circumscribed circle (``4 * area / (a*b*c)``). Collinear -> 0; 0 when
    fewer than 3 distinct points."""
    p = _poly(polyline)
    if len(p) < 3 or n_points < 3:
        return 0.0
    q = resample_route(p, n_points)
    p0, p1, p2 = q[:-2], q[1:-1], q[2:]
    a = np.hypot(*(p1 - p0).T)
    b = np.hypot(*(p2 - p1).T)
    c = np.hypot(*(p2 - p0).T)
    d1, d2 = p1 - p0, p2 - p0
    cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    denom = a * b * c
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(denom > 0.0, 2.0 * cross / denom, 0.0)
    return float(k.max()) if len(k) else 0.0


def slope_along(polyline, slope_deg, height, cell_size: float, sample_frac: float):
    """``(max_slope_deg, total_climb_m)`` along the path.

    Samples every ``sample_frac`` cells (vertices included); max of ``slope_deg`` at the
    sampled cells (cell holding each sample, clipped to the grid); climb = sum of positive
    height increments between consecutive samples, heights bilinearly interpolated
    (cell-centre coords ``row = y/cell - 0.5``, mode "nearest")."""
    p = _poly(polyline)
    if len(p) == 0:
        return 0.0, 0.0
    chunks = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        k = max(1, math.ceil(float(np.hypot(*(b - a))) / (sample_frac * cell_size)))
        t = np.arange(1, k + 1) / k
        chunks.append(a + t[:, None] * (b - a))
    s = np.concatenate(chunks)
    slope = np.asarray(slope_deg, dtype=np.float64)
    h, w = slope.shape
    r = np.clip(np.floor(s[:, 1] / cell_size).astype(np.int64), 0, h - 1)
    c = np.clip(np.floor(s[:, 0] / cell_size).astype(np.int64), 0, w - 1)
    max_slope = float(slope[r, c].max())
    hz = map_coordinates(np.asarray(height, dtype=np.float64),
                         [s[:, 1] / cell_size - 0.5, s[:, 0] / cell_size - 0.5],
                         order=1, mode="nearest")
    climb = float(np.clip(np.diff(hz), 0.0, None).sum())
    return max_slope, climb


def mean_path_distance(a, b, n_points: int) -> float:
    """Mean pointwise Euclidean distance (m) between ``a`` and ``b`` after resampling both to
    ``n_points`` evenly spaced points. The dedupe distance."""
    qa = resample_route(_poly(a), n_points)
    qb = resample_route(_poly(b), n_points)
    return float(np.hypot(*(qa - qb).T).mean())


def count_distinct(paths, dedupe_dist_m: float, n_points: int) -> int:
    """Number of groups among ``paths``. Greedy in input order: a path joins the first existing
    group whose representative (its first member) is within ``dedupe_dist_m`` by
    :func:`mean_path_distance` (``<=``), otherwise it starts a new group."""
    reps: list[np.ndarray] = []
    for p in paths:
        for r in reps:
            if mean_path_distance(p, r, n_points) <= dedupe_dist_m:
                break
        else:
            reps.append(p)
    return len(reps)
