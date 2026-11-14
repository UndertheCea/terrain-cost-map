"""Expert planner (implementation.md section 7.8).

Sections
--------
1. Frame helpers: ``cells_to_metres``, ``metres_to_cells``.
2. Planners and route cost (step 7a): ``weighted_astar``, ``min_cost_paths_from``,
   ``route_cost``, ``path_length``.
3. Shortcut, smoothing, resampling (step 7b): ``shortcut_route``, ``smooth_route``,
   ``resample_route``, ``detour_ratio``, ``to_tile_frame``, ``from_tile_frame``.

Frame rule: functions that take a cost grid work in that grid's own frame, i.e. cell
``(r, c)`` has its centre at ``((c + 0.5) * cell, (r + 0.5) * cell)`` metres (x east
along columns, y south along rows). Callers working on a tile pass the tile's sub-grid
and shift coordinates by the tile origin themselves.

Edge rule shared by both planners: 8 neighbours; a move costs its length in metres
(``cell`` or ``cell * sqrt(2)``) times the mean of the two cells' costs; allowed whenever
both cells are finite. Blocked cells are ``inf``.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

# --------------------------------------------------------------------------- frames


def cells_to_metres(cells, cell_size: float) -> np.ndarray:
    """``(row, col)`` cells -> ``(x, y)`` cell-centre metres, float64 ``[n, 2]``."""
    a = np.asarray(cells, dtype=np.float64).reshape(-1, 2)
    return np.stack([(a[:, 1] + 0.5) * cell_size, (a[:, 0] + 0.5) * cell_size], axis=1)


def metres_to_cells(xy, cell_size: float) -> np.ndarray:
    """``(x, y)`` metres -> ``(row, col)`` int cells by floor, ``[n, 2]``."""
    a = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return np.stack([np.floor(a[:, 1] / cell_size), np.floor(a[:, 0] / cell_size)], axis=1).astype(np.int64)


# --------------------------------------------------------------- planners and route_cost

_SQRT2 = math.sqrt(2.0)
_MOVES = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _check_cell(cost: np.ndarray, cell) -> tuple[int, int] | None:
    r, c = int(cell[0]), int(cell[1])
    h, w = cost.shape
    if not (0 <= r < h and 0 <= c < w) or not np.isfinite(cost[r, c]):
        return None
    return r, c


def weighted_astar(cost, start, goal, cell_size: float):
    """Reference planner. Returns ``(cells int [k, 2] (row, col), total_cost)`` or ``None``.

    Heuristic: straight-line metres times the smallest finite cost (admissible, so the
    path is a cheapest one). Ties are broken by insertion order (deterministic).
    """
    cost = np.asarray(cost, dtype=np.float64)
    s, g = _check_cell(cost, start), _check_cell(cost, goal)
    if s is None or g is None:
        return None
    if s == g:
        return np.array([s], dtype=np.int64), 0.0
    h, w = cost.shape
    finite = np.isfinite(cost)
    cmin = float(cost[finite].min())
    flat = cost.ravel().tolist()
    ok = finite.ravel().tolist()
    offs = []
    for dr, dc in _MOVES:
        offs.append((dr, dc, dr * w + dc, cell_size * (_SQRT2 if dr and dc else 1.0)))
    gr, gc = g
    hk = cmin * cell_size
    sqrt = math.sqrt
    n = h * w
    gcost = [math.inf] * n
    parent = [-1] * n
    closed = bytearray(n)
    si, gi = s[0] * w + s[1], gr * w + gc
    gcost[si] = 0.0
    heap = [(hk * sqrt((s[0] - gr) ** 2 + (s[1] - gc) ** 2), 0, si)]
    counter = 1
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        _, _, i = pop(heap)
        if closed[i]:
            continue
        if i == gi:
            break
        closed[i] = 1
        r, c = divmod(i, w)
        gi0 = gcost[i]
        ci = flat[i]
        for dr, dc, off, ln in offs:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue
            j = i + off
            if closed[j] or not ok[j]:
                continue
            ng = gi0 + ln * 0.5 * (ci + flat[j])
            if ng < gcost[j]:
                gcost[j] = ng
                parent[j] = i
                push(heap, (ng + hk * sqrt((nr - gr) ** 2 + (nc - gc) ** 2), counter, j))
                counter += 1
    if gcost[gi] == math.inf:
        return None
    path = []
    i = gi
    while i != -1:
        path.append(divmod(i, w))
        i = parent[i]
    path.reverse()
    return np.array(path, dtype=np.int64), float(gcost[gi])


def min_cost_paths_from(cost, start, goals, cell_size: float):
    """One MCP search from ``start`` serving every goal.

    Returns a list (one entry per goal) of ``(cells int [k, 2], total_cost)`` or ``None``
    (blocked/outside/unreachable goal, or blocked/outside start).

    Uses ``skimage.graph.MCP_Geometric(fully_connected=True, sampling=(cell, cell))``,
    whose edge cost is length_in_sampling_units x mean of the two cells' costs (verified in
    tests). ``inf`` cells are replaced by ``-1``: MCP treats negative cells as impassable
    (cumulative cost ``inf``). Costs are passed as float64.
    """
    from skimage.graph import MCP_Geometric

    cost = np.asarray(cost, dtype=np.float64)
    goals = [tuple(int(v) for v in gl) for gl in goals]
    s = _check_cell(cost, start)
    if s is None:
        return [None] * len(goals)
    c = np.where(np.isfinite(cost), cost, -1.0)
    mcp = MCP_Geometric(c, fully_connected=True, sampling=(cell_size, cell_size))
    cum, _ = mcp.find_costs([s])
    out = []
    for gl in goals:
        if _check_cell(cost, gl) is None or not np.isfinite(cum[gl]):
            out.append(None)
            continue
        path = np.array(mcp.traceback(gl), dtype=np.int64).reshape(-1, 2)
        out.append((path, float(cum[gl])))
    return out


def path_length(polyline_xy) -> float:
    """Sum of segment lengths of an ``[n, 2]`` polyline."""
    p = np.asarray(polyline_xy, dtype=np.float64).reshape(-1, 2)
    if len(p) < 2:
        return 0.0
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


def route_cost(cost, polyline_xy, cell_size: float, sample_frac: float) -> float:
    """Cost of an arbitrary polyline (metres, grid frame) on ``cost``.

    Each segment is split into ``ceil(length / (sample_frac * cell))`` equal pieces
    (at least 1); a piece contributes length x cost of the cell holding its midpoint.
    ``inf`` if any vertex or midpoint is outside the grid or in a non-finite cell.
    """
    cost = np.asarray(cost)
    p = np.asarray(polyline_xy, dtype=np.float64).reshape(-1, 2)
    h, w = cost.shape

    def cell_costs(pts):
        rc = metres_to_cells(pts, cell_size)
        r, c = rc[:, 0], rc[:, 1]
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        v = np.full(len(pts), np.inf)
        v[inside] = cost[r[inside], c[inside]]
        return v

    if len(p) == 0:
        return 0.0
    if not np.all(np.isfinite(cell_costs(p))):
        return math.inf
    step = sample_frac * cell_size
    total = 0.0
    for a, b in zip(p[:-1], p[1:]):
        length = float(np.hypot(*(b - a)))
        if length == 0.0:
            continue
        k = max(1, math.ceil(length / step))
        t = (np.arange(k) + 0.5) / k
        mids = a + t[:, None] * (b - a)
        v = cell_costs(mids)
        if not np.all(np.isfinite(v)):
            return math.inf
        total += float(v.sum()) * length / k
    return total


# ------------------------------------------------- shortcut, smoothing, resampling (step 7b)


# Spline evaluation spacing is the brief's "at most half a cell", not a tunable; the safety
# factor oversamples because chord-length parametrisation is not exactly arc-length uniform.
_EVAL_SPACING_CELLS = 0.5
_EVAL_SAFETY = 1.25


def shortcut_route(cells, cost, cell_size: float, tol: float, sample_frac: float,
                   valid_sample_frac: float, lookahead: int) -> np.ndarray:
    """Greedy line-of-sight shortcut of a cell path; returns float64 ``[m, 2]`` metres.

    From anchor ``i`` take the farthest ``j`` whose straight segment has finite
    ``route_cost <= (1 + tol) x`` (cost of the original polyline stretch i..j). Stretch costs
    come from a cumulative sum. Speed: candidates with ``cmin * straight_length >
    (1 + tol) * stretch`` cannot pass (cmin = smallest finite cost) and are dropped by one
    vectorised test; the surviving candidates are scanned upward from ``i + 1`` and the scan
    stops after ``lookahead`` consecutive failures (the farthest success so far wins). The
    caller passes ``cfg.expert.smooth.shortcut_lookahead``. A segment must also pass
    ``is_clear`` at ``valid_sample_frac`` (``cfg.expert.valid_sample_frac``) so no blocked
    cell is touched.
    Ends are exactly the first and last cell centres.
    """
    pts = cells_to_metres(cells, cell_size)
    n = len(pts)
    if n <= 2:
        return pts
    cost = np.asarray(cost)
    cmin = float(cost[np.isfinite(cost)].min())
    edge = np.array([route_cost(cost, pts[k:k + 2], cell_size, sample_frac) for k in range(n - 1)])
    edge = np.where(np.isfinite(edge), edge, 1e18)
    cum = np.concatenate([[0.0], np.cumsum(edge)])
    keep = [0]
    i = 0
    while i < n - 1:
        js = np.arange(i + 1, n)
        d = np.hypot(*(pts[js] - pts[i]).T)
        limit = (1.0 + tol) * (cum[js] - cum[i])
        cand = js[cmin * d <= limit * (1.0 + 1e-9)]
        best = i + 1
        fails = 0
        for j in cand:
            if j <= i + 1:
                continue
            c = route_cost(cost, pts[[i, j]], cell_size, sample_frac)
            if (math.isfinite(c) and c <= (1.0 + tol) * (cum[j] - cum[i])
                    and is_clear(cost, pts[[i, j]], cell_size, valid_sample_frac)):
                best = int(j)
                fails = 0
            else:
                fails += 1
                if fails >= lookahead:
                    break
        keep.append(best)
        i = best
    return pts[keep]


def is_clear(cost, poly, cell_size: float, sample_frac: float) -> bool:
    """True when samples every ``sample_frac`` cells along ``poly`` (vertices included) all lie
    inside the grid in finite cells."""
    cost = np.asarray(cost)
    h, w = cost.shape
    chunks = [poly[:1]]
    for a, b in zip(poly[:-1], poly[1:]):
        k = max(1, math.ceil(float(np.hypot(*(b - a))) / (sample_frac * cell_size)))
        t = np.arange(1, k + 1) / k
        chunks.append(a + t[:, None] * (b - a))
    rc = metres_to_cells(np.concatenate(chunks), cell_size)
    r, c = rc[:, 0], rc[:, 1]
    if np.any((r < 0) | (r >= h) | (c < 0) | (c >= w)):
        return False
    return bool(np.all(np.isfinite(cost[r, c])))


def smooth_route(polyline, cost, cell_size: float, smooth_cfg, sample_frac: float,
                 valid_sample_frac: float, raw_cost: float):
    """Smoothing-spline fit with pinned ends. Returns ``(polyline [m, 2], strength | None)``.

    Strengths are tried strongest first (``s = strength * n_points``, A12) on the input
    densified to at most one cell per segment. A candidate (evaluated at <= half-cell
    spacing, ends pinned exactly) is accepted when its ``route_cost`` is finite and
    ``<= (1 + cost_margin) * raw_cost`` and ``is_clear`` at ``valid_sample_frac`` holds.
    Otherwise the input polyline is returned with strength ``None``. An input with at most
    two distinct points is already straight: it is returned unchanged (strength = the
    strongest one if it passes the same checks, else ``None``).
    """
    from scipy.interpolate import splev, splprep

    poly = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
    limit = (1.0 + smooth_cfg.cost_margin) * raw_cost

    def ok(cand):
        c = route_cost(cost, cand, cell_size, sample_frac)
        return math.isfinite(c) and c <= limit and is_clear(cost, cand, cell_size, valid_sample_frac)

    keep = np.ones(len(poly), dtype=bool)
    keep[1:] = np.any(np.diff(poly, axis=0) != 0, axis=1)
    uniq = poly[keep]
    if len(uniq) <= 2:
        return poly, (smooth_cfg.strengths[0] if ok(poly) else None)
    dense = [uniq[:1]]
    for a, b in zip(uniq[:-1], uniq[1:]):
        k = max(1, math.ceil(float(np.hypot(*(b - a))) / cell_size))
        dense.append(a + (np.arange(1, k + 1) / k)[:, None] * (b - a))
    dense = np.concatenate(dense)
    m = len(dense)
    length = path_length(uniq)
    npts = int(math.ceil(_EVAL_SAFETY * length / (_EVAL_SPACING_CELLS * cell_size))) + 2
    u_eval = np.linspace(0.0, 1.0, npts)
    for strength in smooth_cfg.strengths:
        try:
            tck, _ = splprep([dense[:, 0], dense[:, 1]], k=min(3, m - 1), s=float(strength) * m)
            x, y = splev(u_eval, tck)
        except Exception:
            continue
        cand = np.stack([x, y], axis=1)
        cand[0], cand[-1] = poly[0], poly[-1]
        if np.all(np.isfinite(cand)) and ok(cand):
            return cand, float(strength)
    return poly, None


def resample_route(polyline, n: int) -> np.ndarray:
    """``n`` points evenly spaced along arc length; ends are exactly the polyline's ends."""
    p = np.asarray(polyline, dtype=np.float64).reshape(-1, 2)
    seg = np.hypot(*np.diff(p, axis=0).T) if len(p) > 1 else np.zeros(0)
    total = float(seg.sum())
    if total == 0.0:
        return np.repeat(p[:1], n, axis=0)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, total, n)
    out = np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], axis=1)
    out[0], out[-1] = p[0], p[-1]
    return out


def detour_ratio(polyline, start_xy, goal_xy) -> float:
    """Path length / straight distance start->goal (1.0 if both 0, ``inf`` if only straight is 0)."""
    length = path_length(polyline)
    straight = float(np.hypot(*(np.asarray(goal_xy, dtype=np.float64) - np.asarray(start_xy, dtype=np.float64))))
    if straight == 0.0:
        return 1.0 if length == 0.0 else math.inf
    return length / straight


def to_tile_frame(xy, tile_size_cells: int, cell_size: float) -> np.ndarray:
    """Tile metres (0..size*cell) -> ``(u, v)`` in [-1, 1]."""
    a = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return 2.0 * a / (tile_size_cells * cell_size) - 1.0


def from_tile_frame(uv, tile_size_cells: int, cell_size: float) -> np.ndarray:
    """Inverse of ``to_tile_frame``."""
    a = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    return (a + 1.0) * 0.5 * (tile_size_cells * cell_size)
