"""Expert planner (implementation.md section 7.8).

Sections
--------
1. Frame helpers: ``cells_to_metres``, ``metres_to_cells``.
2. Planners and route cost (step 7a): ``weighted_astar``, ``min_cost_paths_from``,
   ``route_cost``, ``path_length``.
3. Shortcut, smoothing, resampling (step 7b): ``shortcut_route``, ``smooth_route``,
   ``resample_route``, ``detour_ratio``, ``to_tile_frame``, ``from_tile_frame``.
4. Query sampling (step 7c): ``sample_keepout``, ``rasterise_keepout_tile``, ``sample_queries``,
   ``balance_by_detour``, ``sample_tile_queries``, ``run_queries`` (writes ``queries.jsonl``).
5. Per-round planning (step 7d): ``dedupe_routes``, ``plan_tile``, ``compare_rounds``,
   ``summary_compare``, ``run_expert`` (writes ``round_<n>/routes.jsonl`` + ``expert.meta.json``).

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
import json
import math
import os
from pathlib import Path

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


def _lookup(cost, pts, cell_size: float) -> np.ndarray:
    """Cost of the cell holding each point (``inf`` outside the grid or for non-finite points)."""
    h, w = cost.shape
    fr = np.floor(pts[:, 1] / cell_size)
    fc = np.floor(pts[:, 0] / cell_size)
    inside = (fr >= 0) & (fr < h) & (fc >= 0) & (fc < w)  # False for nan
    v = np.full(len(pts), np.inf)
    v[inside] = cost[fr[inside].astype(np.int64), fc[inside].astype(np.int64)]
    return v


def _pieces(k: np.ndarray):
    """For piece counts ``k`` (int [m]) -> (segment index, local index) of every piece."""
    seg = np.repeat(np.arange(len(k)), k)
    start = np.cumsum(k) - k
    return seg, np.arange(seg.size) - start[seg]


def _segment_costs(cost, a, b, cell_size: float, sample_frac: float) -> np.ndarray:
    """``route_cost`` of each segment ``a[m] -> b[m]`` at once (``inf`` where its endpoints or
    any piece midpoint is outside the grid / non-finite; zero-length segments cost 0)."""
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    k = np.maximum(1, np.ceil(length / (sample_frac * cell_size))).astype(np.int64)
    k[length == 0.0] = 0
    seg, loc = _pieces(k)
    t = (loc + 0.5) / k[seg]
    v = _lookup(cost, a[seg] + t[:, None] * d[seg], cell_size)
    sums = np.zeros(len(a))
    nz = k > 0
    if v.size:
        sums[nz] = np.add.reduceat(v, (np.cumsum(k) - k)[nz])
    out = sums * length / np.maximum(k, 1)
    bad = ~np.isfinite(_lookup(cost, a, cell_size)) | ~np.isfinite(_lookup(cost, b, cell_size))
    out[bad] = np.inf
    return out


def route_cost(cost, polyline_xy, cell_size: float, sample_frac: float) -> float:
    """Cost of an arbitrary polyline (metres, grid frame) on ``cost``.

    Each segment is split into ``ceil(length / (sample_frac * cell))`` equal pieces
    (at least 1); a piece contributes length x cost of the cell holding its midpoint.
    ``inf`` if any vertex or midpoint is outside the grid or in a non-finite cell.
    Vectorised over all segments.
    """
    cost = np.asarray(cost)
    p = np.asarray(polyline_xy, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        return 0.0
    if not np.all(np.isfinite(_lookup(cost, p, cell_size))):
        return math.inf
    if len(p) == 1:
        return 0.0
    seg = _segment_costs(cost, p[:-1], p[1:], cell_size, sample_frac)
    if not np.all(np.isfinite(seg)):
        return math.inf
    return float(seg.sum())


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
    edge = _segment_costs(cost, pts[:-1], pts[1:], cell_size, sample_frac)
    edge = np.where(np.isfinite(edge), edge, 1e18)
    cum = np.concatenate([[0.0], np.cumsum(edge)])
    block = max(1, int(lookahead))
    keep = [0]
    i = 0
    while i < n - 1:
        js = np.arange(i + 1, n)
        d = np.hypot(*(pts[js] - pts[i]).T)
        limit = (1.0 + tol) * (cum[js] - cum[i])
        cand = js[cmin * d <= limit * (1.0 + 1e-9)]
        cand = cand[cand > i + 1]
        best = i + 1
        fails = 0
        pos = 0
        done = False
        while pos < len(cand) and not done:
            blk = cand[pos:pos + block]
            pos += len(blk)
            a = np.broadcast_to(pts[i], (len(blk), 2))
            b = pts[blk]
            ok = ~_coarse_blocked(cost, a, b, cell_size, sample_frac)
            if ok.any():
                c = _segment_costs(cost, a[ok], b[ok], cell_size, sample_frac)
                ok[ok] = np.isfinite(c) & (c <= (1.0 + tol) * (cum[blk[ok]] - cum[i]))
            if ok.any():
                ok[ok] = _segments_clear(cost, a[ok], b[ok], cell_size, valid_sample_frac)
            for flag, j in zip(ok.tolist(), blk.tolist()):
                if flag:
                    best = j
                    fails = 0
                else:
                    fails += 1
                    if fails >= lookahead:
                        done = True
                        break
        keep.append(best)
        i = best
    return pts[keep]


def _coarse_blocked(cost, a, b, cell_size: float, sample_frac: float, stride: int = 8) -> np.ndarray:
    """Cheap pre-test: True where some (every ``stride``-th) piece midpoint of the segment is
    outside the grid / non-finite, i.e. ``route_cost`` is certainly ``inf``."""
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    k = np.maximum(1, np.ceil(length / (sample_frac * cell_size))).astype(np.int64)
    k[length == 0.0] = 0
    seg, loc = _pieces((k + stride - 1) // stride)
    loc = loc * stride
    v = _lookup(cost, a[seg] + ((loc + 0.5) / k[seg])[:, None] * d[seg], cell_size)
    return np.bincount(seg, weights=(~np.isfinite(v)).astype(np.float64), minlength=len(a)) > 0


def _segments_clear(cost, a, b, cell_size: float, sample_frac: float) -> np.ndarray:
    """``is_clear`` of each two-point polyline ``a[m] -> b[m]`` (bool [m])."""
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    k = np.maximum(1, np.ceil(length / (sample_frac * cell_size))).astype(np.int64)
    seg, loc = _pieces(k)
    v = _lookup(cost, a[seg] + ((loc + 1) / k[seg])[:, None] * d[seg], cell_size)
    bad = np.bincount(seg, weights=(~np.isfinite(v)).astype(np.float64), minlength=len(a))
    return (bad == 0) & np.isfinite(_lookup(cost, a, cell_size))


# A sample within this distance of a cell boundary touches the cells on both sides. Numeric
# tolerance, not a tuning value: it only decides which cell a boundary point belongs to.
_BOUNDARY_EPS_M = 1e-6


def is_clear(cost, poly, cell_size: float, sample_frac: float) -> bool:
    """True when samples every ``sample_frac`` cells along ``poly`` (vertices included) all lie
    inside the grid in finite cells.

    A sample lying on a cell boundary (within ``_BOUNDARY_EPS_M``) is clear when ANY cell it
    touches is finite. A diagonal move between two free cells (allowed, section 7.8: no corner
    rule) passes exactly through the shared corner of the two other cells; that zero-length
    touch is not a crossing, and without this rule floating-point rounding decided it (ASSUMPTIONS
    A26).
    """
    cost = np.asarray(cost)
    poly = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    a, b = poly[:-1], poly[1:]
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    k = np.maximum(1, np.ceil(length / (sample_frac * cell_size))).astype(np.int64)
    seg, loc = _pieces(k)
    pts = np.concatenate([poly[:1], a[seg] + ((loc + 1) / k[seg])[:, None] * d[seg]])
    ok = np.zeros(len(pts), dtype=bool)
    for dx in (-_BOUNDARY_EPS_M, _BOUNDARY_EPS_M):
        for dy in (-_BOUNDARY_EPS_M, _BOUNDARY_EPS_M):
            ok |= np.isfinite(_lookup(cost, pts + np.array([dx, dy]), cell_size))
    return bool(ok.all())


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


# ------------------------------------------------------------------ Query sampling (step 7c)

QUERY_PREFIXES = ("seed", "tiles", "expert", "fusion", "kart", "geometry", "grid", "site",
                  "scale", "validity", "align")
QUERIES_NAME = "queries.jsonl"
QUERIES_META = "queries.meta.json"

_EIGHT = np.ones((3, 3), dtype=int)


def sample_keepout(tile, rng, cfg) -> list[list[int]]:
    """Random forbidden rectangles ``[r0, c0, r1, c1]`` in tile cells (half-open).

    With probability ``keepout.query_share`` (and only if ``max_zones > 0``) draw
    ``integers(1, max_zones + 1)`` rectangles; each side is uniform in ``keepout.size_m``
    metres, converted with ``round(m / cell)`` (at least 1, at most the tile size), and the
    position is uniform among those keeping the rectangle inside the tile.
    """
    ko = cfg.expert.keepout
    if ko.max_zones <= 0 or rng.random() >= ko.query_share:
        return []
    size = int(tile["size"])
    cell = cfg.grid.cell_size_m
    lo, hi = ko.size_m
    rects = []
    for _ in range(int(rng.integers(1, ko.max_zones + 1))):
        h = min(size, max(1, int(round(rng.uniform(lo, hi) / cell))))
        w = min(size, max(1, int(round(rng.uniform(lo, hi) / cell))))
        r0 = int(rng.integers(0, size - h + 1))
        c0 = int(rng.integers(0, size - w + 1))
        rects.append([r0, c0, r0 + h, c0 + w])
    return rects


def rasterise_keepout_tile(rects, size: int) -> np.ndarray:
    """bool ``[size, size]`` mask of half-open tile-cell rectangles."""
    m = np.zeros((size, size), dtype=bool)
    for r0, c0, r1, c1 in rects:
        m[max(0, r0):max(0, r1), max(0, c0):max(0, c1)] = True
    return m


def sample_queries(tile, blocked_inflated_tile, rng, cfg, n: int) -> list[dict]:
    """Up to ``n`` candidate (start, goal) pairs in tile cells.

    Per candidate: keep-out zones are drawn first; free = not inflated-blocked and not keep-out;
    free cells are labelled 8-connected. A start is drawn uniformly among free cells, then a goal
    uniformly among free cells of the same region at least ``min_separation_frac * size * cell``
    metres away (cell-centre distance). Up to ``max_attempts_per_query`` attempts, each redrawing
    the start (keep-out stays); no valid pair -> the candidate is skipped. Returns dicts with
    ``index`` (candidate number), ``start``, ``goal`` (``[row, col]``) and ``keepout``.
    """
    from scipy import ndimage

    size = int(tile["size"])
    cell = cfg.grid.cell_size_m
    min_d = cfg.expert.min_separation_frac * size * cell
    blocked = np.asarray(blocked_inflated_tile, dtype=bool)
    out = []
    for idx in range(n):
        rects = sample_keepout(tile, rng, cfg)
        free = ~blocked & ~rasterise_keepout_tile(rects, size)
        labels, _ = ndimage.label(free, structure=_EIGHT)
        free_idx = np.flatnonzero(free.ravel())
        if len(free_idx) == 0:
            continue
        regions: dict[int, np.ndarray] = {}
        for _ in range(cfg.expert.max_attempts_per_query):
            s = int(free_idx[rng.integers(len(free_idx))])
            sr, sc = divmod(s, size)
            lab = int(labels[sr, sc])
            if lab not in regions:
                regions[lab] = np.flatnonzero((labels == lab).ravel())
            reg = regions[lab]
            rr, cc = np.divmod(reg, size)
            far = reg[np.hypot(rr - sr, cc - sc) * cell >= min_d]
            if len(far) == 0:
                continue
            g = int(far[rng.integers(len(far))])
            gr, gc = divmod(g, size)
            out.append({"index": idx, "start": [sr, sc], "goal": [gr, gc], "keepout": rects})
            break
    return out


def detour_group(ratio: float, edges) -> int:
    """Group index: 0 below the first edge (near-straight, A11), i for edges[i-1] <= ratio <
    edges[i], ``len(edges)`` at or above the last edge."""
    return int(np.searchsorted(np.asarray(edges, dtype=np.float64), ratio, side="right"))


def balance_by_detour(candidates, cfg, rng) -> list[int]:
    """Indices (positions in ``candidates``, sorted) of the candidates to keep.

    Each candidate is a dict with ``detour_ratio``. Groups: ``detour_group`` over
    ``expert.detour_bins`` (group 0 = near-straight). Let Q = ``queries_per_tile``. The kept total
    T starts at ``min(Q, len(candidates))`` and the near-straight quota is
    ``floor(max_straight_share * T)``; if the available candidates cannot fill T
    (S straight and N non-straight candidates: ``min(S, quota) + min(N, T - min(S, quota)) < T``),
    T shrinks to what is available and the quota is recomputed, until stable. So the
    near-straight kept count never exceeds ``floor(max_straight_share * kept_total)``, and when
    enough non-straight candidates exist they fill the rest. Non-straight picks go round-robin
    over the non-straight groups in ascending order, each group shuffled with ``rng`` first;
    straight picks are a random subset.
    """
    edges = cfg.expert.detour_bins
    groups: list[list[int]] = [[] for _ in range(len(edges) + 1)]
    for i, c in enumerate(candidates):
        groups[detour_group(c["detour_ratio"], edges)].append(i)
    for g in groups:  # shuffle every group once, in fixed group order
        rng.shuffle(g)
    straight, others = groups[0], groups[1:]
    n_ns = sum(len(g) for g in others)
    total = min(cfg.expert.queries_per_tile, len(candidates))
    while True:
        s = min(len(straight), int(math.floor(cfg.expert.max_straight_share * total)))
        n = min(n_ns, total - s)
        if s + n == total:
            break
        total = s + n
    kept = list(straight[:s])
    pos = [0] * len(others)
    while n > 0:
        for k, g in enumerate(others):
            if n > 0 and pos[k] < len(g):
                kept.append(g[pos[k]])
                pos[k] += 1
                n -= 1
    return sorted(int(i) for i in kept)


def sample_tile_queries(tile, rasters, cfg, site_name: str) -> list[dict]:
    """Query records for one tile (run once per site, geometry only).

    ``rasters``: dict with site-grid arrays ``geom_cost`` and ``blocked_inflated``. Generator:
    ``rng_for(seed, site, tile_id, "queries")``. ``ceil(queries_per_tile * candidate_factor)``
    candidates are sampled, each planned on ``fuse_cost(geom, 0, w_g, 0)`` (``w_g`` of
    ``expert.query_preset``) with inflated-blocked and its keep-out as ``inf`` (batch planner,
    one search per start; no path -> dropped). The detour ratio comes from the shortcut polyline.
    ``balance_by_detour`` picks the kept ones; ``query_id`` = ``f"{tile_id}_q{k:03d}"``, k = rank
    in kept order. Cells are site-grid cells, ``*_xy`` are site metres (cell centres).
    """
    from .config import rng_for
    from .fusion import expert_cost_map, fuse_cost, preset_weights

    size = int(tile["size"])
    r0, c0 = int(tile["row0"]), int(tile["col0"])
    cell = cfg.grid.cell_size_m
    win = (slice(r0, r0 + size), slice(c0, c0 + size))
    geom = np.asarray(rasters["geom_cost"][win], dtype=np.float32)
    infl = np.asarray(rasters["blocked_inflated"][win], dtype=bool)
    rng = rng_for(cfg.seed, site_name, tile["tile_id"], "queries")
    ncand = int(math.ceil(cfg.expert.queries_per_tile * cfg.expert.candidate_factor))
    cands = sample_queries(tile, infl, rng, cfg, ncand)
    w_g = preset_weights(cfg, cfg.expert.query_preset)[0]
    fused = fuse_cost(geom, np.zeros_like(geom), w_g, 0.0)
    sm = cfg.expert.smooth
    planned = []
    for cd in cands:
        cost = expert_cost_map(fused, infl, rasterise_keepout_tile(cd["keepout"], size))
        res = min_cost_paths_from(cost, cd["start"], [cd["goal"]], cell)[0]
        if res is None:
            continue
        poly = shortcut_route(res[0], cost, cell, sm.shortcut_tol, cfg.expert.route_sample_frac,
                              cfg.expert.valid_sample_frac, sm.shortcut_lookahead)
        ends = cells_to_metres([cd["start"], cd["goal"]], cell)
        planned.append(dict(cd, detour_ratio=float(detour_ratio(poly, ends[0], ends[1]))))
    kept = balance_by_detour(planned, cfg, rng)
    records = []
    for k, i in enumerate(kept):
        cd = planned[i]
        st = [int(v) for v in cd["start"]]
        gl = [int(v) for v in cd["goal"]]
        s_site, g_site = [r0 + st[0], c0 + st[1]], [r0 + gl[0], c0 + gl[1]]
        sxy = cells_to_metres([s_site], cell)[0]
        gxy = cells_to_metres([g_site], cell)[0]
        records.append({
            "site": site_name,
            "tile_id": tile["tile_id"],
            "query_id": f"{tile['tile_id']}_q{k:03d}",
            "start_cell": s_site, "goal_cell": g_site,
            "start_xy": [float(sxy[0]), float(sxy[1])], "goal_xy": [float(gxy[0]), float(gxy[1])],
            "start_tile_cell": st, "goal_tile_cell": gl,
            "keepout": [[int(v) for v in r] for r in cd["keepout"]],
            "geom_detour_ratio": float(cd["detour_ratio"]),
            "detour_bin": detour_group(cd["detour_ratio"], cfg.expert.detour_bins),
        })
    return records


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def run_queries(site_data_folder, site_grid, tiles, cfg, force: bool = False) -> list[dict]:
    """Sample queries for every tile and write ``queries.jsonl`` + ``queries.meta.json``.

    Reads ``geom_cost.npy`` and ``blocked_inflated.npy`` from the folder. Skips (and reads the
    existing file) when both outputs exist and the recorded ``config_hash`` over
    ``QUERY_PREFIXES`` matches, unless ``force``. Returns the records.
    """
    from .config import config_hash, config_to_dict

    folder = Path(site_data_folder)
    qpath, mpath = folder / QUERIES_NAME, folder / QUERIES_META
    digest = config_hash(cfg, QUERY_PREFIXES)
    if not force and qpath.is_file() and mpath.is_file():
        try:
            recorded = json.loads(mpath.read_text(encoding="utf-8")).get("config_hash")
        except (OSError, ValueError):
            recorded = None
        if recorded == digest:
            with open(qpath, encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]
    rasters = {"geom_cost": np.load(folder / "geom_cost.npy", mmap_mode="r"),
               "blocked_inflated": np.load(folder / "blocked_inflated.npy", mmap_mode="r")}
    records: list[dict] = []
    per_tile: dict[str, int] = {}
    for t in tiles:
        rec = sample_tile_queries(t, rasters, cfg, site_grid.name)
        per_tile[str(t["tile_id"])] = len(rec)
        records.extend(rec)
    per_bin = {str(b): 0 for b in range(len(cfg.expert.detour_bins) + 1)}
    for r in records:
        per_bin[str(r["detour_bin"])] += 1
    full = config_to_dict(cfg)
    meta = {
        "stage": "queries",
        "config": {k: full[k] for k in QUERY_PREFIXES},
        "config_hash": digest,
        "input_files": ["blocked_inflated.npy", "geom_cost.npy", "tiles.jsonl"],
        "n_queries": len(records),
        "queries_per_tile": per_tile,
        "queries_per_detour_bin": per_bin,
        "keepout_share": (sum(1 for r in records if r["keepout"]) / len(records)) if records else 0.0,
    }
    folder.mkdir(parents=True, exist_ok=True)
    _atomic_text(qpath, "".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    _atomic_text(mpath, json.dumps(meta, sort_keys=True, indent=2) + "\n")
    return records


# ------------------------------------------------------------ Per-round planning (step 7d)

EXPERT_PREFIXES = ("expert", "fusion", "dataset.n_waypoints", "grid.cell_size_m")
ROUTES_NAME = "routes.jsonl"
EXPERT_META = "expert.meta.json"


def dedupe_routes(routes, cfg) -> list[dict]:
    """Greedy merge of near-identical routes within one query, in input (preset) order.

    Routes are dicts with ``presets`` (list), ``polyline`` and ``is_shortest``. Baseline
    (``is_shortest``) routes are never merged and never absorb others. A non-baseline route
    joins the first earlier representative with ``mean_path_distance <= dedupe_dist_m``
    (``cfg.dataset.n_waypoints`` points). The representative's copy lists every preset of its
    group (``weights``, if present, is merged the same way). Inputs are not mutated.
    """
    from .metrics import mean_path_distance

    n = cfg.dataset.n_waypoints
    out: list[dict] = []
    reps: list[dict] = []
    for r in routes:
        if r.get("is_shortest"):
            out.append(dict(r))
            continue
        for rep in reps:
            if mean_path_distance(r["polyline"], rep["polyline"], n) <= cfg.expert.dedupe_dist_m:
                rep["presets"] = list(rep["presets"]) + [p for p in r["presets"] if p not in rep["presets"]]
                if "weights" in rep or "weights" in r:
                    rep["weights"] = {**rep.get("weights", {}), **r.get("weights", {})}
                break
        else:
            rep = dict(r)
            rep["presets"] = list(r["presets"])
            if "weights" in r:
                rep["weights"] = dict(r["weights"])
            reps.append(rep)
            out.append(rep)
    return out


def _rounded(a, nd: int) -> list[list[float]]:
    return [[round(float(x), nd) + 0.0 for x in row] for row in np.asarray(a).reshape(-1, 2)]


def plan_tile(tile, queries, rasters, cfg, round: int, stats: dict | None = None) -> list[dict]:
    """Route records for the queries of one tile (see implementation.md 7.8).

    ``rasters``: site-grid arrays ``geom_cost``, ``sem_cost``, ``blocked_inflated``. Every preset
    of ``all_presets(cfg)`` (including ``shortest``) is planned on its own cost map
    (``expert_cost_map`` of the tile's fused cost, inflated mask and the query's keep-out), then
    shortcut, smoothed, resampled and deduplicated (``shortest`` is never merged). Costs are
    ``route_cost`` on the cost map of the representative preset. ``costs_by_preset`` is the
    record's smoothed route measured on every preset's map. A query with no route is dropped;
    ``stats["dropped"]`` (if a dict is given) counts them.
    """
    from .fusion import all_presets, expert_cost_map, fuse_cost, preset_weights

    size = int(tile["size"])
    r0, c0 = int(tile["row0"]), int(tile["col0"])
    cell = cfg.grid.cell_size_m
    win = (slice(r0, r0 + size), slice(c0, c0 + size))
    geom = np.asarray(rasters["geom_cost"][win], dtype=np.float32)
    sem = np.asarray(rasters["sem_cost"][win], dtype=np.float32)
    infl = np.asarray(rasters["blocked_inflated"][win], dtype=bool)
    presets = all_presets(cfg)
    weights = {p: preset_weights(cfg, p) for p in presets}
    fused = {p: fuse_cost(geom, sem, *weights[p]) for p in presets}
    sm, nw = cfg.expert.smooth, cfg.dataset.n_waypoints
    rsf, vsf = cfg.expert.route_sample_frac, cfg.expert.valid_sample_frac
    offset = np.array([c0 * cell, r0 * cell])
    shortest = presets[-1]
    records: list[dict] = []
    for q in queries:
        keep = rasterise_keepout_tile(q["keepout"], size)
        maps = {p: expert_cost_map(fused[p], infl, keep) for p in presets}
        start, goal = q["start_tile_cell"], q["goal_tile_cell"]
        routes = []
        for p in presets:
            cost = maps[p]
            if cfg.expert.planner == "astar":
                res = weighted_astar(cost, start, goal, cell)
            else:
                res = min_cost_paths_from(cost, start, [goal], cell)[0]
            if res is None:
                continue
            cells, planner_cost = res
            raw_poly = cells_to_metres(cells, cell)
            raw_cost = route_cost(cost, raw_poly, cell, rsf)
            short = shortcut_route(cells, cost, cell, sm.shortcut_tol, rsf, vsf, sm.shortcut_lookahead)
            poly, strength = smooth_route(short, cost, cell, sm, rsf, vsf, raw_cost)
            routes.append({
                "presets": [p], "weights": {p: list(weights[p])}, "is_shortest": p == shortest,
                "planner_cost": float(planner_cost), "raw_cost": float(raw_cost),
                "smooth_cost": float(route_cost(cost, poly, cell, rsf)),
                "smooth_strength": strength, "polyline": poly,
            })
        kept = dedupe_routes(routes, cfg)
        if not kept:
            if stats is not None:
                stats["dropped"] = stats.get("dropped", 0) + 1
            continue
        sxy, gxy = np.asarray(q["start_xy"], float), np.asarray(q["goal_xy"], float)
        for k, r in enumerate(kept):
            poly = r["polyline"]
            wp = resample_route(poly, nw)
            uv = to_tile_frame(wp, size, cell)
            site_poly = np.asarray(poly, float) + offset
            site_poly[0], site_poly[-1] = sxy, gxy
            uv[0] = to_tile_frame(sxy - offset, size, cell)[0]
            uv[-1] = to_tile_frame(gxy - offset, size, cell)[0]
            records.append({
                "site": q["site"], "tile_id": q["tile_id"], "query_id": q["query_id"],
                "round": int(round), "route_id": f"{q['query_id']}_r{k}",
                "presets": list(r["presets"]),
                "weights": {p: [float(v) for v in w] for p, w in r["weights"].items()},
                "is_shortest": bool(r["is_shortest"]),
                "planner_cost": r["planner_cost"], "raw_cost": r["raw_cost"],
                "smooth_cost": r["smooth_cost"],
                "costs_by_preset": {p: float(route_cost(maps[p], poly, cell, rsf)) for p in presets},
                "length_m": float(path_length(poly)),
                "detour_ratio": float(detour_ratio(poly, poly[0], poly[-1])),
                "smooth_strength": r["smooth_strength"],
                "polyline_xy": _rounded(site_poly, 4),
                "waypoints_uv": _rounded(uv, 6),
            })
    return records


def compare_rounds(routes_a, routes_b, cfg) -> list[dict]:
    """Per (query_id, preset) present in both rounds: mean path distance moved and cost change.

    The record holding a preset is the one whose ``presets`` contains it. Output is ordered by
    query then preset order of round A.
    """
    from .metrics import mean_path_distance

    def index(routes):
        d: dict = {}
        for r in routes:
            for p in r["presets"]:
                d.setdefault((r["query_id"], p), r)
        return d

    ia, ib = index(routes_a), index(routes_b)
    out = []
    for (qid, p), ra in ia.items():
        rb = ib.get((qid, p))
        if rb is None:
            continue
        out.append({
            "query_id": qid, "preset": p,
            "moved_m": float(mean_path_distance(ra["polyline_xy"], rb["polyline_xy"], cfg.dataset.n_waypoints)),
            "cost_a": float(ra["smooth_cost"]), "cost_b": float(rb["smooth_cost"]),
            "cost_change": float(rb["smooth_cost"] - ra["smooth_cost"]),
        })
    return out


def summary_compare(rows, cfg) -> dict:
    """Mean/median moved distance and share of pairs moving more than ``dedupe_dist_m``."""
    moved = np.array([r["moved_m"] for r in rows], dtype=np.float64)
    if len(moved) == 0:
        return {"n_pairs": 0, "mean_moved_m": 0.0, "median_moved_m": 0.0, "share_moved": 0.0}
    return {"n_pairs": int(len(moved)), "mean_moved_m": float(moved.mean()),
            "median_moved_m": float(np.median(moved)),
            "share_moved": float((moved > cfg.expert.dedupe_dist_m).mean())}


def _sha16_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def run_expert(site_data_folder, site_grid, tiles, queries, round: int, cfg, force: bool = False) -> dict:
    """Plan all queries for one round; write ``round_<n>/routes.jsonl`` and ``expert.meta.json``.

    Needs ``geom_cost.npy``, ``blocked_inflated.npy``, ``queries.jsonl`` and
    ``round_<n>/sem_cost.npy``. Skips when both outputs exist and the config hash and every
    input hash match, unless ``force``. Only this round's folder is written. Returns the meta.
    """
    from .config import config_hash, config_to_dict

    folder = Path(site_data_folder)
    out = folder / f"round_{int(round)}"
    sem_path = out / "sem_cost.npy"
    if not sem_path.is_file():
        raise FileNotFoundError(f"{sem_path} not found: run run_semantics for round {int(round)} first")
    for n in ("geom_cost.npy", "blocked_inflated.npy", QUERIES_NAME):
        if not (folder / n).is_file():
            raise FileNotFoundError(f"{folder / n} not found")
    digest = config_hash(cfg, EXPERT_PREFIXES)
    inputs = {
        "blocked_inflated.npy": _sha16_file(folder / "blocked_inflated.npy"),
        "geom_cost.npy": _sha16_file(folder / "geom_cost.npy"),
        QUERIES_NAME: _sha16_file(folder / QUERIES_NAME),
        f"round_{int(round)}/sem_cost.npy": _sha16_file(sem_path),
    }
    rpath, mpath = out / ROUTES_NAME, out / EXPERT_META
    if not force and rpath.is_file() and mpath.is_file():
        try:
            old = json.loads(mpath.read_text(encoding="utf-8"))
            if old.get("config_hash") == digest and old.get("inputs") == inputs:
                return old
        except (OSError, ValueError):
            pass
    rasters = {"geom_cost": np.load(folder / "geom_cost.npy", mmap_mode="r"),
               "sem_cost": np.load(sem_path, mmap_mode="r"),
               "blocked_inflated": np.load(folder / "blocked_inflated.npy", mmap_mode="r")}
    by_tile: dict[str, list] = {}
    for q in queries:
        by_tile.setdefault(str(q["tile_id"]), []).append(q)
    stats = {"dropped": 0}
    records: list[dict] = []
    for t in tiles:
        qs = by_tile.get(str(t["tile_id"]))
        if qs:
            records.extend(plan_tile(t, qs, rasters, cfg, round, stats))
    group_sizes: dict[str, int] = {}
    strengths: dict[str, int] = {}
    det: dict[str, list] = {}
    for r in records:
        if not r["is_shortest"]:
            k = str(len(r["presets"]))
            group_sizes[k] = group_sizes.get(k, 0) + 1
        k = "fallback" if r["smooth_strength"] is None else repr(float(r["smooth_strength"]))
        strengths[k] = strengths.get(k, 0) + 1
        for p in r["presets"]:
            det.setdefault(p, []).append(r["detour_ratio"])
    full = config_to_dict(cfg)
    config = {}
    for pre in EXPERT_PREFIXES:
        node = full
        for part in pre.split("."):
            node = node[part]
        config[pre] = node
    meta = {
        "stage": "expert", "round": int(round), "config": config, "config_hash": digest,
        "inputs": inputs,
        "summary": {
            "n_queries": len(queries), "n_routes": len(records),
            "n_baseline_routes": sum(1 for r in records if r["is_shortest"]),
            "n_dropped_queries": int(stats["dropped"]),
            "routes_per_group_size": group_sizes,
            "smooth_strength_histogram": strengths,
            "mean_detour_ratio_per_preset": {p: float(np.mean(v)) for p, v in det.items()},
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    _atomic_text(rpath, "".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    _atomic_text(mpath, json.dumps(meta, sort_keys=True, indent=2) + "\n")
    return meta
