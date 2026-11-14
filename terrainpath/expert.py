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
