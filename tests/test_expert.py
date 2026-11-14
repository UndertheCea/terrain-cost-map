"""Tests for terrainpath.expert."""
import heapq
import math
import time

import numpy as np
import pytest

from terrainpath.expert import (
    cells_to_metres,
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


def test_astar_timing_512():
    rng = np.random.default_rng(0)
    cost = rng.uniform(1, 20, (512, 512)).astype(np.float32)
    t0 = time.perf_counter()
    res = weighted_astar(cost, (0, 0), (511, 511), 1.0)
    dt = time.perf_counter() - t0
    print(f"weighted_astar 512x512 corner-to-corner: {dt:.2f} s")
    assert res is not None and dt < 30
