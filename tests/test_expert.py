"""Tests for terrainpath.expert."""
import heapq
import json
import math
import time

import numpy as np
import pytest

from terrainpath.expert import (
    cells_to_metres,
    detour_ratio,
    from_tile_frame,
    resample_route,
    shortcut_route,
    smooth_route,
    to_tile_frame,
    metres_to_cells,
    min_cost_paths_from,
    path_length,
    route_cost,
    weighted_astar,
)

# --- planners and route_cost (step 7a) ---

CELL = 2.0
OCTILE_BOUND = math.sqrt(4 - 2 * math.sqrt(2))  # 1.0824


def _poly(cells):
    return cells_to_metres(cells, CELL)


def _random_grid(rng, shape, p_inf=0.15):
    g = rng.uniform(1, 20, shape).astype(np.float32)
    g[rng.random(shape) < p_inf] = np.inf
    return g


def _dijkstra(cost, s, t, cell):
    h, w = cost.shape
    dist = {s: 0.0}
    pq = [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, math.inf):
            continue
        if u == t:
            return d
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == dc == 0:
                    continue
                v = (u[0] + dr, u[1] + dc)
                if not (0 <= v[0] < h and 0 <= v[1] < w) or not np.isfinite(cost[v]):
                    continue
                nd = d + cell * math.hypot(dr, dc) * 0.5 * (float(cost[u]) + float(cost[v]))
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
    return None


def _plan(planner, cost, s, g):
    if planner == "astar":
        return weighted_astar(cost, s, g, CELL)
    return min_cost_paths_from(cost, s, [g], CELL)[0]


def test_frame_roundtrip():
    cells = np.array([[0, 0], [3, 5], [7, 2]])
    xy = cells_to_metres(cells, 2.5)
    assert xy.dtype == np.float64
    assert np.allclose(xy[1], [(5 + 0.5) * 2.5, (3 + 0.5) * 2.5])
    assert (metres_to_cells(xy, 2.5) == cells).all()


@pytest.mark.parametrize("planner", ["astar", "batch"])
def test_uniform_cost_length_bounds(planner):
    cost = np.full((40, 60), 3.0, dtype=np.float32)
    for s, g in [((2, 3), (35, 50)), ((20, 5), (21, 55)), ((0, 0), (39, 5))]:
        cells, total = _plan(planner, cost, s, g)
        assert tuple(cells[0]) == s and tuple(cells[-1]) == g
        length = path_length(_poly(cells))
        straight = float(np.hypot(*(np.array(g) - np.array(s)))) * CELL
        assert straight - 1e-9 <= length <= straight * OCTILE_BOUND + 1e-9
        assert total == pytest.approx(length * 3.0, rel=1e-9)


def test_start_equals_goal():
    cost = np.ones((5, 5), dtype=np.float32)
    cells, total = weighted_astar(cost, (2, 2), (2, 2), CELL)
    assert cells.tolist() == [[2, 2]] and total == 0.0


@pytest.mark.parametrize("planner", ["astar", "batch"])
def test_cheap_stripe_is_used(planner):
    cost = np.full((41, 80), 10.0, dtype=np.float32)
    cost[18:23, :] = 1.0
    cells, _ = _plan(planner, cost, (14, 3), (27, 76))
    in_stripe = ((cells[:, 0] >= 18) & (cells[:, 0] < 23)).mean()
    assert in_stripe > 0.8


@pytest.mark.parametrize("planner", ["astar", "batch"])
def test_wall_with_gap(planner):
    cost = np.ones((30, 30), dtype=np.float32)
    cost[:, 15] = np.inf
    cost[22:24, 15] = 1.0
    cells, total = _plan(planner, cost, (3, 3), (4, 27))
    assert np.isfinite(total)
    at_wall = cells[cells[:, 1] == 15]
    assert len(at_wall) >= 1 and set(at_wall[:, 0]) <= {22, 23}
    assert np.isfinite(cost[cells[:, 0], cells[:, 1]]).all()


def test_enclosed_and_blocked():
    cost = np.ones((20, 20), dtype=np.float32)
    cost[8:13, 8:13] = np.inf
    cost[10, 10] = 1.0  # enclosed goal
    assert weighted_astar(cost, (0, 0), (10, 10), CELL) is None
    res = min_cost_paths_from(cost, (0, 0), [(10, 10), (19, 19)], CELL)
    assert res[0] is None and res[1] is not None
    # blocked / outside start or goal
    assert weighted_astar(cost, (8, 8), (19, 19), CELL) is None
    assert weighted_astar(cost, (0, 0), (9, 9), CELL) is None
    assert weighted_astar(cost, (0, 0), (20, 0), CELL) is None
    assert weighted_astar(cost, (-1, 0), (5, 5), CELL) is None
    assert min_cost_paths_from(cost, (8, 8), [(19, 19)], CELL) == [None]
    assert min_cost_paths_from(cost, (0, 0), [(9, 9), (25, 0)], CELL) == [None, None]


def test_mcp_edge_rule_and_inf_handling():
    """MCP_Geometric edge = length x mean of the two cells' costs; inf and negative are impassable."""
    from skimage.graph import MCP_Geometric

    c = np.array([[1, 3, 1], [1, 5, 1], [1, 1, 1.0]])
    cum, _ = MCP_Geometric(c, fully_connected=True, sampling=(2.0, 2.0)).find_costs([(0, 0)])
    assert cum[0, 1] == pytest.approx(2.0 * (1 + 3) / 2)
    assert cum[1, 0] == pytest.approx(2.0 * (1 + 1) / 2)
    assert cum[1, 1] == pytest.approx(2.0 + 2.0 * (1 + 5) / 2)  # cheaper than the diagonal
    diag = np.array([[1, 9], [9, 1.0]])
    cum, _ = MCP_Geometric(diag, fully_connected=True, sampling=(2.0, 2.0)).find_costs([(0, 0)])
    assert cum[1, 1] == pytest.approx(2.0 * math.sqrt(2) * (1 + 1) / 2)
    for bad in (np.inf, -1.0):
        c2 = np.ones((3, 3))
        c2[:, 1] = bad  # wall: column 1 impassable
        cum, _ = MCP_Geometric(c2, fully_connected=True).find_costs([(0, 0)])
        assert np.isinf(cum[1, 1]) and np.isinf(cum[0, 1])
        assert np.isinf(cum[0, 2]) and np.isinf(cum[2, 2])


def test_planners_agree_random():
    rng = np.random.default_rng(7)
    n_none = n_ok = 0
    for shape in [(60, 80), (70, 55), (60, 60)]:
        cost = _random_grid(rng, shape)
        cell = float(rng.uniform(0.5, 3))
        cost[30:35, 30:35] = np.inf
        cost[32, 32] = 2.0  # unreachable pocket
        free = np.argwhere(np.isfinite(cost))
        for si in rng.choice(len(free), 4, replace=False):
            s = tuple(int(v) for v in free[si])
            goals = [tuple(int(v) for v in free[i]) for i in rng.choice(len(free), 8, replace=False)]
            goals.append((32, 32))
            batch = min_cost_paths_from(cost, s, goals, cell)
            for gl, b in zip(goals, batch):
                a = weighted_astar(cost, s, gl, cell)
                if a is None or b is None:
                    assert a is None and b is None
                    n_none += 1
                    continue
                n_ok += 1
                assert a[1] == pytest.approx(b[1], rel=1e-6)
                assert tuple(b[0][0]) == s and tuple(b[0][-1]) == gl
    assert n_none > 0 and n_ok > 50


def test_astar_matches_bruteforce_dijkstra():
    rng = np.random.default_rng(3)
    for _ in range(15):
        cost = _random_grid(rng, (12, 15), 0.25)
        free = np.argwhere(np.isfinite(cost))
        for _ in range(6):
            s, g = (tuple(int(v) for v in free[i]) for i in rng.choice(len(free), 2))
            ref = _dijkstra(cost, s, g, 1.5)
            got = weighted_astar(cost, s, g, 1.5)
            if ref is None:
                assert got is None
            else:
                assert got[1] == pytest.approx(ref, rel=1e-9)


def test_route_cost_basic():
    cost = np.full((10, 10), 4.0, dtype=np.float32)
    line = np.array([[1.0, 5.0], [15.0, 5.0]])
    assert route_cost(cost, line, CELL, 0.25) == pytest.approx(4.0 * 14.0)
    assert route_cost(cost, line[:1], CELL, 0.25) == 0.0
    cost[2, 4] = np.inf  # covers x in [8, 10), y in [4, 6)
    assert route_cost(cost, line, CELL, 0.25) == math.inf
    assert route_cost(cost, np.array([[9.0, 5.0]]), CELL, 0.25) == math.inf
    cost[2, 4] = 4.0
    assert route_cost(cost, np.array([[1.0, 5.0], [25.0, 5.0]]), CELL, 0.25) == math.inf
    assert route_cost(cost, np.array([[1.0, 5.0], [-1.0, 5.0]]), CELL, 0.25) == math.inf


def test_route_cost_close_to_planner_cost():
    rng = np.random.default_rng(11)
    cost = rng.uniform(1, 3, (50, 60)).astype(np.float32)
    cells, total = weighted_astar(cost, (3, 4), (45, 55), CELL)
    rc = route_cost(cost, _poly(cells), CELL, 0.25)
    assert rc == pytest.approx(total, rel=0.05)


# --- reference (pre-vectorisation) implementations, kept to check equivalence ---

def _ref_route_cost(cost, polyline_xy, cell_size: float, sample_frac: float) -> float:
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


def _ref_is_clear(cost, poly, cell_size: float, sample_frac: float) -> bool:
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


def _ref_shortcut_route(cells, cost, cell_size: float, tol: float, sample_frac: float,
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
    edge = np.array([_ref_route_cost(cost, pts[k:k + 2], cell_size, sample_frac) for k in range(n - 1)])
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
            c = _ref_route_cost(cost, pts[[i, j]], cell_size, sample_frac)
            if (math.isfinite(c) and c <= (1.0 + tol) * (cum[j] - cum[i])
                    and _ref_is_clear(cost, pts[[i, j]], cell_size, valid_sample_frac)):
                best = int(j)
                fails = 0
            else:
                fails += 1
                if fails >= lookahead:
                    break
        keep.append(best)
        i = best
    return pts[keep]


def _rand_poly(rng, shape, cell, n):
    h, w = shape
    lo = np.array([-2.0, -2.0]) * cell
    hi = np.array([w + 2.0, h + 2.0]) * cell
    p = rng.uniform(lo, hi, (n, 2))
    if n > 2 and rng.random() < 0.5:
        p[1] = p[0]  # zero-length segment
    return p


def test_route_cost_and_is_clear_match_reference():
    from terrainpath.expert import is_clear
    rng = np.random.default_rng(21)
    n_inf = n_fin = 0
    for trial in range(300):
        shape = (int(rng.integers(5, 40)), int(rng.integers(5, 40)))
        cell = float(rng.uniform(0.5, 3))
        cost = _random_grid(rng, shape, p_inf=float(rng.choice([0.0, 0.02, 0.2])))
        sf = float(rng.choice([0.1, 0.25, 0.5]))
        if trial % 3 == 0:  # inside the grid only, mostly finite
            p = rng.uniform(0, 1, (int(rng.integers(1, 12)), 2)) * np.array([shape[1], shape[0]]) * cell
        else:
            p = _rand_poly(rng, shape, cell, int(rng.integers(0, 12)))
        a, b = _ref_route_cost(cost, p, cell, sf), route_cost(cost, p, cell, sf)
        if math.isinf(a):
            assert b == math.inf
            n_inf += 1
        else:
            assert b == pytest.approx(a, rel=1e-9, abs=1e-12)
            n_fin += 1
        if len(p):
            assert is_clear(cost, p, cell, sf) == _ref_is_clear(cost, p, cell, sf)
    assert n_inf > 20 and n_fin > 20
    assert route_cost(np.ones((4, 4), np.float32), np.array([[np.nan, 1.0], [2.0, 2.0]]), 1.0, 0.25) == math.inf


def test_shortcut_matches_reference_random():
    n_short = 0
    for seed in range(12):
        rng = np.random.default_rng(300 + seed)
        shape = (int(rng.integers(30, 90)), int(rng.integers(30, 90)))
        cost = _random_grid(rng, shape, p_inf=float(rng.choice([0.0, 0.05, 0.15])))
        if seed % 3 == 0:
            cost[:, shape[1] // 2] = np.inf
            cost[int(rng.integers(0, shape[0])), shape[1] // 2] = 3.0
        cell = float(rng.choice([1.0, 2.0]))
        free = np.argwhere(np.isfinite(cost))
        for _ in range(5):
            s, g = (tuple(int(v) for v in free[i]) for i in rng.choice(len(free), 2))
            res = weighted_astar(cost, s, g, cell)
            if res is None:
                continue
            tol = float(rng.choice([0.0, 0.02, 0.1]))
            look = int(rng.choice([1, 3, 10, 40]))
            args = (res[0], cost, cell, tol, SF, VSF, look)
            ref, got = _ref_shortcut_route(*args), shortcut_route(*args)
            np.testing.assert_array_equal(got, ref)
            n_short += len(got) < len(res[0])
    assert n_short > 10


def test_astar_timing_512():
    rng = np.random.default_rng(0)
    cost = rng.uniform(1, 20, (512, 512)).astype(np.float32)
    t0 = time.perf_counter()
    res = weighted_astar(cost, (0, 0), (511, 511), 1.0)
    dt = time.perf_counter() - t0
    print(f"weighted_astar 512x512 corner-to-corner: {dt:.2f} s")
    assert res is not None and dt < 30


# --- shortcut, smoothing, resampling (step 7b) ---

from types import SimpleNamespace  # noqa: E402

SMOOTH = SimpleNamespace(shortcut_tol=0.02, cost_margin=0.05, strengths=(1.0, 0.25, 0.1, 0.04, 0.01))
SF = 0.25
VSF = 0.1  # expert.valid_sample_frac
LOOK = 40  # expert.smooth.shortcut_lookahead


def test_shortcut_uniform_staircase():
    cost = np.full((60, 60), 3.0, dtype=np.float32)
    cells, _ = weighted_astar(cost, (2, 3), (50, 40), CELL)
    raw = route_cost(cost, _poly(cells), CELL, SF)
    sc = shortcut_route(cells, cost, CELL, 0.02, SF, VSF, LOOK)
    assert len(sc) <= 4 and len(sc) < len(cells)
    assert route_cost(cost, sc, CELL, SF) <= 1.02 * raw
    np.testing.assert_array_equal(sc[0], _poly(cells)[0])
    np.testing.assert_array_equal(sc[-1], _poly(cells)[-1])


def test_shortcut_respects_walls():
    cost = np.full((30, 30), 2.0, dtype=np.float32)
    cost[:, 15] = np.inf
    cost[20, 15] = 2.0  # gap
    cells, _ = weighted_astar(cost, (5, 3), (5, 26), CELL)
    sc = shortcut_route(cells, cost, CELL, 0.02, SF, VSF, LOOK)
    assert math.isfinite(route_cost(cost, sc, CELL, SF))
    assert len(sc) >= 3
    dense = np.concatenate([np.linspace(a, b, 200) for a, b in zip(sc[:-1], sc[1:])])
    rc = metres_to_cells(dense, CELL)
    assert np.all(np.isfinite(cost[rc[:, 0], rc[:, 1]]))
    assert np.any((rc[:, 1] == 15) & (rc[:, 0] == 20))


def _check_dense(cost, poly):
    seg = []
    for a, b in zip(poly[:-1], poly[1:]):
        k = max(1, math.ceil(np.hypot(*(b - a)) / (0.1 * CELL)))
        seg.append(a + (np.arange(k + 1) / k)[:, None] * (b - a))
    rc = metres_to_cells(np.concatenate(seg), CELL)
    assert np.all((rc[:, 0] >= 0) & (rc[:, 0] < cost.shape[0]) & (rc[:, 1] >= 0) & (rc[:, 1] < cost.shape[1]))
    assert np.all(np.isfinite(cost[rc[:, 0], rc[:, 1]]))


def test_smoothing_margin_and_validity_random():
    n_applied = 0
    for seed in range(4):
        rng = np.random.default_rng(100 + seed)
        cost = _random_grid(rng, (60, 70), p_inf=0.12)
        for _ in range(8):
            s = (int(rng.integers(0, 60)), int(rng.integers(0, 70)))
            g = (int(rng.integers(0, 60)), int(rng.integers(0, 70)))
            res = weighted_astar(cost, s, g, CELL)
            if res is None or len(res[0]) < 3:
                continue
            cells = res[0]
            rawpoly = _poly(cells)
            raw = route_cost(cost, rawpoly, CELL, SF)
            sc = shortcut_route(cells, cost, CELL, SMOOTH.shortcut_tol, SF, VSF, LOOK)
            out, strength = smooth_route(sc, cost, CELL, SMOOTH, SF, VSF, raw)
            c = route_cost(cost, out, CELL, SF)
            assert math.isfinite(c)
            if strength is not None:
                assert c <= (1 + SMOOTH.cost_margin) * raw
                n_applied += 1
            _check_dense(cost, out)
            np.testing.assert_array_equal(out[0], rawpoly[0])
            np.testing.assert_array_equal(out[-1], rawpoly[-1])
    assert n_applied > 0


def test_smoothing_applied_on_open_ground():
    cost = np.full((60, 60), 3.0, dtype=np.float32)
    cells, _ = weighted_astar(cost, (2, 3), (50, 40), CELL)
    poly = _poly(cells)
    raw = route_cost(cost, poly, CELL, SF)
    out, strength = smooth_route(poly, cost, CELL, SMOOTH, SF, VSF, raw)
    assert strength is not None
    assert route_cost(cost, out, CELL, SF) <= 1.05 * raw
    # degenerate inputs do not crash
    two = np.array([[3.0, 3.0], [30.0, 40.0]])
    o2, _ = smooth_route(two, cost, CELL, SMOOTH, SF, VSF, route_cost(cost, two, CELL, SF))
    np.testing.assert_array_equal(o2, two)
    rep = np.array([[3.0, 3.0], [3.0, 3.0], [30.0, 3.0], [30.0, 3.0]])
    smooth_route(rep, cost, CELL, SMOOTH, SF, VSF, route_cost(cost, rep, CELL, SF))
    line = np.array([[3.0, 3.0], [20.0, 3.0], [40.0, 3.0]])
    o3, _ = smooth_route(line, cost, CELL, SMOOTH, SF, VSF, route_cost(cost, line, CELL, SF))
    assert np.allclose(o3[:, 1], 3.0, atol=1e-6)


@pytest.mark.parametrize("n", [2, 3, 64])
def test_resample(n):
    line = np.array([[1.0, 2.0], [41.0, 32.0]])
    r = resample_route(line, n)
    assert r.shape == (n, 2)
    np.testing.assert_array_equal(r[0], line[0])
    np.testing.assert_array_equal(r[-1], line[-1])
    d = np.hypot(*np.diff(r, axis=0).T)
    assert np.allclose(d, d.mean(), rtol=1e-6)
    # curved polyline: arc-length positions along the input are equally spaced
    t = np.linspace(0, math.pi, 50)
    curve = np.stack([20 * np.cos(t), 20 * np.sin(t)], axis=1)
    r = resample_route(curve, n)
    np.testing.assert_array_equal(r[0], curve[0])
    np.testing.assert_array_equal(r[-1], curve[-1])
    seg = np.hypot(*np.diff(curve, axis=0).T)
    s_in = np.concatenate([[0], np.cumsum(seg)])
    pos = []
    for q in r:
        best = (math.inf, 0.0)
        for k in range(len(curve) - 1):
            a, b = curve[k], curve[k + 1]
            tt = np.clip(np.dot(q - a, b - a) / np.dot(b - a, b - a), 0, 1)
            dist = np.hypot(*(a + tt * (b - a) - q))
            if dist < best[0]:
                best = (dist, s_in[k] + tt * seg[k])
        assert best[0] < 1e-9
        pos.append(best[1])
    assert np.allclose(np.diff(pos), s_in[-1] / (n - 1), rtol=1e-6)
    z = resample_route(np.array([[5.0, 6.0], [5.0, 6.0]]), n)
    assert z.shape == (n, 2) and np.all(z == [5.0, 6.0])


def test_detour_ratio():
    assert detour_ratio(np.array([[0.0, 0], [3, 4], [6, 8]]), (0, 0), (6, 8)) == pytest.approx(1.0)
    L = np.array([[0.0, 0], [10, 0], [10, 10]])
    assert detour_ratio(L, (0, 0), (10, 10)) == pytest.approx(20 / math.hypot(10, 10))
    assert detour_ratio(np.array([[1.0, 1.0]]), (1, 1), (1, 1)) == 1.0
    assert detour_ratio(np.array([[1.0, 1.0], [2, 1], [1, 1]]), (1, 1), (1, 1)) == math.inf


def test_tile_frame():
    size, cell = 64, 1.5
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, size * cell, (20, 2))
    np.testing.assert_allclose(from_tile_frame(to_tile_frame(xy, size, cell), size, cell), xy, atol=1e-9)
    corners = np.array([[0.0, 0.0], [size * cell, size * cell]])
    np.testing.assert_allclose(to_tile_frame(corners, size, cell), [[-1, -1], [1, 1]], atol=1 / size)
    centres = cells_to_metres([[0, 0], [size - 1, size - 1]], cell)
    assert np.all(np.abs(to_tile_frame(centres, size, cell)) < 1)


def test_shortcut_smooth_timing_512():
    rng = np.random.default_rng(5)
    cost = rng.uniform(1, 4, (512, 512)).astype(np.float32)
    cost[rng.random((512, 512)) < 0.05] = np.inf
    cost[0, 0] = cost[511, 511] = 2.0
    cells, _ = weighted_astar(cost, (0, 0), (511, 511), 1.0)
    raw = route_cost(cost, cells_to_metres(cells, 1.0), 1.0, SF)
    t0 = time.perf_counter()
    sc = shortcut_route(cells, cost, 1.0, SMOOTH.shortcut_tol, SF, VSF, LOOK)
    t1 = time.perf_counter()
    out, strength = smooth_route(sc, cost, 1.0, SMOOTH, SF, VSF, raw)
    t2 = time.perf_counter()
    print(f"path {len(cells)} cells -> shortcut {len(sc)} pts {t1 - t0:.2f} s; smooth {t2 - t1:.2f} s (strength {strength})")
    assert t2 - t0 < 10
    assert math.isfinite(route_cost(cost, out, 1.0, SF))


def test_is_clear():
    from terrainpath.expert import is_clear
    cost = np.full((10, 10), 2.0, dtype=np.float32)
    cost[5, 5] = np.inf  # x in [10, 12), y in [10, 12)
    assert is_clear(cost, np.array([[1.0, 1.0], [19.0, 3.0]]), CELL, 0.1)
    assert not is_clear(cost, np.array([[1.0, 1.0], [19.0, 19.0]]), CELL, 0.1)
    assert not is_clear(cost, np.array([[1.0, 1.0], [25.0, 1.0]]), CELL, 0.1)


# --- query sampling (step 7c) ---

from terrainpath.expert import (  # noqa: E402
    balance_by_detour,
    rasterise_keepout_tile,
    run_queries,
    sample_keepout,
    sample_queries,
    sample_tile_queries,
)


def _tile(size=64, row0=0, col0=0, tid="t0"):
    return {"tile_id": tid, "row0": row0, "col0": col0, "size": size}


def test_keepout_share_zones_sizes(make_config):
    cfg = make_config()
    tile = _tile()
    rng = np.random.default_rng(0)
    cell = cfg.grid.cell_size_m
    lo, hi = cfg.expert.keepout.size_m
    n, with_zone = 2000, 0
    for _ in range(n):
        rects = sample_keepout(tile, rng, cfg)
        with_zone += bool(rects)
        assert len(rects) <= cfg.expert.keepout.max_zones
        for r0, c0, r1, c1 in rects:
            assert 0 <= r0 < r1 <= 64 and 0 <= c0 < c1 <= 64
            for side in (r1 - r0, c1 - c0):
                assert max(1, round(lo / cell)) <= side <= min(64, round(hi / cell))
    assert abs(with_zone / n - cfg.expert.keepout.query_share) < 0.05
    cfg0 = make_config({"expert": {"keepout": {"max_zones": 0}}})
    assert all(sample_keepout(tile, rng, cfg0) == [] for _ in range(50))
    m = rasterise_keepout_tile([[1, 2, 3, 5]], 8)
    assert m.sum() == 6 and m[1:3, 2:5].all()


def _two_region_blocked(size=64):
    b = np.zeros((size, size), bool)
    b[:, size // 2 - 1:size // 2 + 1] = True  # vertical wall, no gap
    return b


def test_sample_queries_free_same_region_far(make_config):
    from scipy import ndimage
    cfg = make_config({"expert": {"keepout": {"query_share": 0.5}, "min_separation_frac": 0.3}})
    tile = _tile()
    blocked = _two_region_blocked()
    rng = np.random.default_rng(1)
    cands = sample_queries(tile, blocked, rng, cfg, 60)
    assert len(cands) > 20
    cell = cfg.grid.cell_size_m
    min_d = cfg.expert.min_separation_frac * 64 * cell
    for cd in cands:
        free = ~blocked & ~rasterise_keepout_tile(cd["keepout"], 64)
        labels, _ = ndimage.label(free, structure=np.ones((3, 3)))
        s, g = tuple(cd["start"]), tuple(cd["goal"])
        assert free[s] and free[g]
        assert labels[s] == labels[g] > 0
        assert np.hypot(s[0] - g[0], s[1] - g[1]) * cell >= min_d - 1e-9
    # two disconnected regions: start and goal are never on different sides of the wall
    assert all((cd["start"][1] < 32) == (cd["goal"][1] < 32) for cd in cands)


def test_sample_queries_gives_up(make_config):
    cfg = make_config()
    blocked = np.ones((64, 64), bool)
    assert sample_queries(_tile(), blocked, np.random.default_rng(0), cfg, 5) == []


def test_balance_by_detour(make_config):
    cfg = make_config({"expert": {"queries_per_tile": 10, "max_straight_share": 0.4}})
    ratios = [1.0] * 30 + [1.1] * 3 + [1.3] * 3 + [2.0] * 3
    cands = [{"detour_ratio": r} for r in ratios]
    k1 = balance_by_detour(cands, cfg, np.random.default_rng(3))
    k2 = balance_by_detour(cands, cfg, np.random.default_rng(3))
    assert k1 == k2 == sorted(k1)
    assert len(k1) <= 10
    straight = sum(ratios[i] < cfg.expert.detour_bins[0] for i in k1)
    assert straight <= math.floor(0.4 * len(k1))
    assert len(k1) == 10 and straight == 4
    others = [ratios[i] for i in k1 if ratios[i] >= 1.05]
    assert others.count(1.1) == 2 and others.count(1.3) == 2 and others.count(2.0) == 2
    few = [{"detour_ratio": 1.0}] * 20 + [{"detour_ratio": 1.3}] * 3
    k = balance_by_detour(few, cfg, np.random.default_rng(0))
    assert len(k) == 5 and sum(few[i]["detour_ratio"] < 1.05 for i in k) == 2
    assert balance_by_detour([], cfg, np.random.default_rng(0)) == []


def _rasters(size=64, seed=0):
    rng = np.random.default_rng(seed)
    geom = rng.uniform(0, 1, (size, size)).astype(np.float32)
    blocked = np.zeros((size, size), bool)
    blocked[20:40, 10:30] = True
    blocked[10:14, 40:60] = True
    return {"geom_cost": geom, "blocked_inflated": blocked}


def test_sample_tile_queries(make_config):
    from terrainpath.fusion import expert_cost_map, fuse_cost, preset_weights
    cfg = make_config({"expert": {"keepout": {"query_share": 0.5}}})
    tile = _tile(tid="a", row0=0, col0=0)
    ras = _rasters()
    recs = sample_tile_queries(tile, ras, cfg, "siteX")
    assert 0 < len(recs) <= cfg.expert.queries_per_tile
    assert recs == sample_tile_queries(tile, ras, cfg, "siteX")
    cell = cfg.grid.cell_size_m
    w_g = preset_weights(cfg, cfg.expert.query_preset)[0]
    fused = fuse_cost(ras["geom_cost"], np.zeros((64, 64), np.float32), w_g, 0.0)
    for k, r in enumerate(recs):
        assert r["query_id"] == f"a_q{k:03d}" and r["site"] == "siteX"
        json.dumps(r)
        cost = expert_cost_map(fused, ras["blocked_inflated"], rasterise_keepout_tile(r["keepout"], 64))
        assert min_cost_paths_from(cost, r["start_tile_cell"], [r["goal_tile_cell"]], cell)[0] is not None
        assert r["start_cell"] == r["start_tile_cell"] and r["goal_cell"] == r["goal_tile_cell"]
        np.testing.assert_allclose(r["start_xy"], cells_to_metres([r["start_cell"]], cell)[0])
        assert r["geom_detour_ratio"] >= 1.0 - 1e-9 and isinstance(r["detour_bin"], int)
    cfg2 = make_config({"seed": 7, "expert": {"keepout": {"query_share": 0.5}}})
    assert sample_tile_queries(tile, ras, cfg2, "siteX") != recs
    # the tile offset is applied to site cells
    big = {"geom_cost": np.pad(ras["geom_cost"], ((10, 0), (20, 0))),
           "blocked_inflated": np.pad(ras["blocked_inflated"], ((10, 0), (20, 0)))}
    off = sample_tile_queries(_tile(tid="a", row0=10, col0=20), big, cfg, "siteX")
    assert off[0]["start_cell"] == [recs[0]["start_cell"][0] + 10, recs[0]["start_cell"][1] + 20]


def _prepare(site, cfg, tmp_path, name):
    from terrainpath.align import run_align
    from terrainpath.geometry import run_geometry
    folder = tmp_path / name
    sg, tiles = run_align(site.path, folder, cfg)
    run_geometry(folder, cfg)
    return folder, sg, tiles


def test_run_queries_end_to_end(flat_site, make_config, tmp_path):
    cfg = make_config()
    folder, sg, tiles = _prepare(flat_site, cfg, tmp_path, "d1")
    assert len(tiles) >= 1
    recs = run_queries(folder, sg, tiles, cfg)
    assert recs
    q, m = folder / "queries.jsonl", folder / "queries.meta.json"
    assert q.is_file() and m.is_file()
    meta = json.loads(m.read_text())
    assert meta["stage"] == "queries" and meta["n_queries"] == len(recs)
    assert sum(meta["queries_per_tile"].values()) == len(recs)
    assert [json.loads(line) for line in q.read_text().splitlines()] == recs
    mtime = q.stat().st_mtime_ns
    again = run_queries(folder, sg, tiles, cfg)
    assert again == recs and q.stat().st_mtime_ns == mtime
    folder2, sg2, tiles2 = _prepare(flat_site, cfg, tmp_path, "d2")
    run_queries(folder2, sg2, tiles2, cfg)
    assert (folder2 / "queries.jsonl").read_bytes() == q.read_bytes()
    assert (folder2 / "queries.meta.json").read_bytes() == m.read_bytes()
    cfg3 = make_config({"seed": 99})
    folder3, sg3, tiles3 = _prepare(flat_site, cfg3, tmp_path, "d3")
    run_queries(folder3, sg3, tiles3, cfg3)
    assert (folder3 / "queries.jsonl").read_bytes() != q.read_bytes()


def test_run_queries_wall_site(wall_site, make_config, tmp_path):
    cfg = make_config()
    folder, sg, tiles = _prepare(wall_site, cfg, tmp_path, "w")
    recs = run_queries(folder, sg, tiles, cfg)
    infl = np.load(folder / "blocked_inflated.npy")
    for r in recs:
        assert not infl[tuple(r["start_cell"])] and not infl[tuple(r["goal_cell"])]


def test_sample_tile_queries_timing_256(make_config):
    """Same code path as a full 512 tile, on a smaller configuration (timing printed, not asserted)."""
    cfg = make_config({"tiles": {"size_cells": 256, "stride_cells": 128}, "expert": {"queries_per_tile": 20}})
    rng = np.random.default_rng(2)
    ras = {"geom_cost": rng.uniform(0, 1, (256, 256)).astype(np.float32),
           "blocked_inflated": rng.random((256, 256)) < 0.05}
    t0 = time.perf_counter()
    recs = sample_tile_queries(_tile(256), ras, cfg, "timing")
    print(f"sample_tile_queries 256x256: {time.perf_counter() - t0:.1f} s, {len(recs)} queries")
    assert recs


# --- per-round planning (step 7d) ---

from terrainpath.expert import (  # noqa: E402
    compare_rounds,
    dedupe_routes,
    is_clear,
    plan_tile,
    run_expert,
    summary_compare,
)


def _sem_cfg(make_config, path, extra=None):
    o = {"semantics": {"provider": "file", "file_path": str(path)}}
    o.update(extra or {})
    return make_config(o)


def _setup(site, make_config, tmp_path, name, sem=None, extra=None):
    """align -> geometry -> queries -> semantics round 0 (file provider, or zero)."""
    from terrainpath.semantics import run_semantics
    extra = {**(extra or {})}
    extra["expert"] = {"queries_per_tile": 3, **extra.get("expert", {})}
    folder, sg, tiles = _prepare(site, make_config(), tmp_path, name)
    if sem is None:
        cfg = make_config({**(extra or {}), "semantics": {"provider": "zero"}})
    else:
        p = tmp_path / f"{name}_sem0.npy"
        np.save(p, sem(sg.shape))
        cfg = _sem_cfg(make_config, p, extra)
    queries = run_queries(folder, sg, tiles, cfg)
    run_semantics(folder, sg, 0, cfg)
    return folder, sg, tiles, queries, cfg


def _all_records(folder, sg, tiles, queries, cfg, rnd=0):
    run_expert(folder, sg, tiles, queries, rnd, cfg)
    p = folder / f"round_{rnd}" / "routes.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()]


def _stripe_arr(shape):
    rows, cols = shape
    arr = np.ones((rows, cols), np.float32)
    arr[int(round(0.45 * rows)):int(round(0.55 * rows)), :] = 0.0
    return arr


def _frac_in_stripe(poly, sem, cell):
    p = np.asarray(poly)
    rr = np.clip((p[:, 1] / cell).astype(int), 0, sem.shape[0] - 1)
    cc = np.clip((p[:, 0] / cell).astype(int), 0, sem.shape[1] - 1)
    return float((sem[rr, cc] == 0).mean())


def test_stripe_balanced_prefers_stripe(stripe_site, make_config, tmp_path):
    folder, sg, tiles, queries, cfg = _setup(stripe_site, make_config, tmp_path, "st", sem=_stripe_arr)
    recs = _all_records(folder, sg, tiles, queries, cfg)
    sem = np.load(folder / "round_0" / "sem_cost.npy")
    cell = cfg.grid.cell_size_m
    bal, short = [], []
    for qid in {r["query_id"] for r in recs}:
        b = [r for r in recs if r["query_id"] == qid and "balanced" in r["presets"]]
        s = [r for r in recs if r["query_id"] == qid and r["is_shortest"]]
        if b and s:
            bal.append(_frac_in_stripe(b[0]["polyline_xy"], sem, cell))
            short.append(_frac_in_stripe(s[0]["polyline_xy"], sem, cell))
    assert bal
    assert sum(bal) > sum(short)
    assert all(b >= s - 0.05 for b, s in zip(bal, short))


def test_wall_all_routes_pass_gap(wall_site, make_config, tmp_path):
    folder, sg, tiles, queries, cfg = _setup(wall_site, make_config, tmp_path, "wl")
    recs = _all_records(folder, sg, tiles, queries, cfg)
    assert recs
    infl = np.load(folder / "blocked_inflated.npy")
    cost = np.where(infl, np.inf, 1.0)
    for r in recs:
        assert is_clear(cost, np.array(r["polyline_xy"]), cfg.grid.cell_size_m, cfg.expert.valid_sample_frac)


def test_record_invariants(flat_site, make_config, tmp_path):
    from terrainpath.fusion import expert_cost_map
    extra = {"expert": {"keepout": {"query_share": 0.7}}}
    folder, sg, tiles, queries, cfg = _setup(flat_site, make_config, tmp_path, "inv", extra=extra)
    recs = _all_records(folder, sg, tiles, queries, cfg)
    assert recs and any(q["keepout"] for q in queries)
    qd = {q["query_id"]: q for q in queries}
    tl = {t["tile_id"]: t for t in tiles}
    infl = np.load(folder / "blocked_inflated.npy")
    cell, nw = cfg.grid.cell_size_m, cfg.dataset.n_waypoints
    for r in recs:
        q, t = qd[r["query_id"]], tl[r["tile_id"]]
        off = np.array([t["col0"] * cell, t["row0"] * cell])
        json.dumps(r)
        assert r["round"] == 0 and r["route_id"].startswith(r["query_id"] + "_r")
        poly = np.array(r["polyline_xy"])
        assert list(poly[0]) == [round(v, 4) for v in q["start_xy"]]
        assert list(poly[-1]) == [round(v, 4) for v in q["goal_xy"]]
        uv = np.array(r["waypoints_uv"])
        assert uv.shape == (nw, 2) and np.all(np.abs(uv) <= 1.0)
        want = to_tile_frame([np.array(q["start_xy"]) - off, np.array(q["goal_xy"]) - off], t["size"], cell)
        assert np.allclose(uv[0], want[0], atol=1e-6) and np.allclose(uv[-1], want[1], atol=1e-6)
        assert r["smooth_cost"] <= (1 + cfg.expert.smooth.cost_margin) * r["raw_cost"] + 1e-9
        win = (slice(t["row0"], t["row0"] + t["size"]), slice(t["col0"], t["col0"] + t["size"]))
        cost = expert_cost_map(np.ones((t["size"],) * 2, np.float32), infl[win],
                               rasterise_keepout_tile(q["keepout"], t["size"]))
        assert is_clear(cost, poly - off, cell, cfg.expert.valid_sample_frac)
        assert set(r["costs_by_preset"]) == {"cautious", "balanced", "direct", "shortest"}
    for qid in {r["query_id"] for r in recs}:
        assert sum(r["is_shortest"] for r in recs if r["query_id"] == qid) == 1


def _route(presets, poly, shortest=False):
    return {"presets": presets, "weights": {p: [1.0, 1.0] for p in presets},
            "polyline": np.array(poly, float), "is_shortest": shortest}


def test_dedupe_routes(make_config):
    cfg = make_config()
    line = [[0, 0], [10, 0]]
    far = [[0, 5], [10, 5]]
    out = dedupe_routes([_route(["cautious"], line), _route(["balanced"], line),
                         _route(["direct"], far), _route(["shortest"], line, True)], cfg)
    assert [o["presets"] for o in out] == [["cautious", "balanced"], ["direct"], ["shortest"]]
    assert set(out[0]["weights"]) == {"cautious", "balanced"}
    assert out[2]["is_shortest"] and not out[0]["is_shortest"]
    out2 = dedupe_routes([_route(["shortest"], line, True), _route(["direct"], line)], cfg)
    assert [o["presets"] for o in out2] == [["shortest"], ["direct"]]


def test_compare_rounds(stripe_site, make_config, tmp_path):
    from terrainpath.semantics import run_semantics
    folder, sg, tiles, queries, cfg = _setup(stripe_site, make_config, tmp_path, "cmp", sem=_stripe_arr)
    a = _all_records(folder, sg, tiles, queries, cfg)
    rows = compare_rounds(a, a, cfg)
    assert rows and all(r["moved_m"] == 0.0 and r["cost_change"] == 0.0 for r in rows)
    assert summary_compare(rows, cfg)["share_moved"] == 0.0
    p2 = tmp_path / "cmp_sem1.npy"
    np.save(p2, _stripe_arr(sg.shape[::-1]).T.copy())  # stripe turned 90 degrees
    cfg2 = _sem_cfg(make_config, p2)
    run_semantics(folder, sg, 1, cfg2)
    b = _all_records(folder, sg, tiles, queries, cfg2, rnd=1)
    s = summary_compare(compare_rounds(a, b, cfg), cfg)
    assert s["n_pairs"] > 0 and s["mean_moved_m"] > 0 and s["share_moved"] > 0
    assert summary_compare([], cfg)["n_pairs"] == 0


def test_run_expert_files_skip_rounds(stripe_site, make_config, tmp_path):
    from terrainpath.semantics import run_semantics
    folder, sg, tiles, queries, cfg = _setup(stripe_site, make_config, tmp_path, "re", sem=_stripe_arr)
    meta = run_expert(folder, sg, tiles, queries, 0, cfg)
    rp, mp = folder / "round_0" / "routes.jsonl", folder / "round_0" / "expert.meta.json"
    assert rp.is_file() and mp.is_file() and meta["stage"] == "expert"
    s = meta["summary"]
    assert s["n_queries"] == len(queries) and s["n_routes"] == len(rp.read_text().splitlines())
    assert s["n_baseline_routes"] + sum(s["routes_per_group_size"].values()) == s["n_routes"]
    text = mp.read_text()
    assert str(tmp_path) not in text and "\\" not in text
    mt = rp.stat().st_mtime_ns
    run_expert(folder, sg, tiles, queries, 0, cfg)
    assert rp.stat().st_mtime_ns == mt
    # changed semantics content reruns
    p2 = tmp_path / "re_sem_b.npy"
    np.save(p2, np.full(sg.shape, 0.5, np.float32))
    cfg2 = _sem_cfg(make_config, p2)
    run_semantics(folder, sg, 0, cfg2)
    run_expert(folder, sg, tiles, queries, 0, cfg2)
    assert rp.stat().st_mtime_ns != mt
    # round 1 leaves round 0 and the queries untouched
    before = {f.name: f.read_bytes() for f in (folder / "round_0").iterdir()}
    qbefore = (folder / "queries.jsonl").read_bytes()
    run_semantics(folder, sg, 1, cfg)
    run_expert(folder, sg, tiles, queries, 1, cfg)
    assert {f.name: f.read_bytes() for f in (folder / "round_0").iterdir()} == before
    assert (folder / "queries.jsonl").read_bytes() == qbefore
    assert (folder / "round_1" / "routes.jsonl").is_file()
    # two fresh runs are byte-identical
    f2, sg2, tiles2, q2, c2 = _setup(stripe_site, make_config, tmp_path, "re2", sem=_stripe_arr)
    run_expert(f2, sg2, tiles2, q2, 0, c2)
    run_expert(folder, sg, tiles, queries, 0, cfg, force=True)  # back to the stripe semantics
    run_semantics(folder, sg, 0, cfg, force=True)
    run_expert(folder, sg, tiles, queries, 0, cfg)
    for n in ("routes.jsonl", "expert.meta.json"):
        assert (f2 / "round_0" / n).read_bytes() == (folder / "round_0" / n).read_bytes()


def test_run_expert_requires_semantics(flat_site, make_config, tmp_path):
    cfg = make_config()
    folder, sg, tiles = _prepare(flat_site, cfg, tmp_path, "nosem")
    queries = run_queries(folder, sg, tiles, cfg)
    with pytest.raises(FileNotFoundError):
        run_expert(folder, sg, tiles, queries, 0, cfg)


def test_planners_agree(flat_site, make_config, tmp_path):
    folder, sg, tiles, queries, cfg = _setup(flat_site, make_config, tmp_path, "pl")
    ras = {"geom_cost": np.load(folder / "geom_cost.npy"),
           "sem_cost": np.load(folder / "round_0" / "sem_cost.npy"),
           "blocked_inflated": np.load(folder / "blocked_inflated.npy")}
    cfg_a = make_config({"expert": {"planner": "astar"}, "semantics": {"provider": "zero"}})
    t = next(t for t in tiles if any(q["tile_id"] == t["tile_id"] for q in queries))
    qs = [q for q in queries if q["tile_id"] == t["tile_id"]][:3]
    da = {(r["query_id"], tuple(r["presets"])): r["planner_cost"] for r in plan_tile(t, qs, ras, cfg_a, 0)}
    db = {(r["query_id"], tuple(r["presets"])): r["planner_cost"] for r in plan_tile(t, qs, ras, cfg, 0)}
    common = set(da) & set(db)
    assert common
    for k in common:
        assert da[k] == pytest.approx(db[k], rel=1e-6)


# --- regression: corner touches (found on Joshimath round 0) ---

def test_is_clear_diagonal_corner_touch_is_not_a_crossing():
    from terrainpath.expert import is_clear
    """A diagonal move between two free cells passes exactly through the corner shared with two
    blocked cells. That touch must count as clear whatever the floating-point rounding, in any
    frame offset; a path that actually enters a blocked cell must still fail."""
    cell = 0.2
    for off in (0.0, 92.6, 102.4, 163.0):          # frame offsets seen on Joshimath
        n0 = int(round(off / cell))
        cost = np.ones((n0 + 4, n0 + 4))
        cost[n0 + 1, n0 + 2] = np.inf               # the two cells across the diagonal
        cost[n0 + 2, n0 + 1] = np.inf
        a = np.array([(n0 + 1 + 0.5) * cell, (n0 + 1 + 0.5) * cell])  # free cell (n0+1, n0+1)
        b = np.array([(n0 + 2 + 0.5) * cell, (n0 + 2 + 0.5) * cell])  # free cell (n0+2, n0+2)
        assert is_clear(cost, np.stack([a, b]), cell, 0.1)
        corner = (a + b) / 2
        assert is_clear(cost, np.stack([corner, corner]), cell, 0.1)
        into = np.array([(n0 + 2 + 0.5) * cell, (n0 + 1 + 0.5) * cell])  # centre of a blocked cell
        assert not is_clear(cost, np.stack([a, into]), cell, 0.1)
