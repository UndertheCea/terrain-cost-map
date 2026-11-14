import math

import numpy as np

from terrainpath import metrics as m

CELL = 10.0
FRAC = 0.1


def test_path_length():
    assert m.path_length(np.array([[0, 0], [3, 0], [3, 4.0]])) == 7.0
    assert m.path_length(np.array([[0, 0], [3, 4.0]])) == 5.0


def test_is_valid():
    blocked = np.zeros((10, 10), bool)
    line = np.array([[5.0, 55.0], [95.0, 55.0]])
    assert m.is_valid(line, blocked, CELL, FRAC)
    blocked[5, 5] = True  # x in [50,60], y in [50,60]
    assert not m.is_valid(line, blocked, CELL, FRAC)
    # clips only the corner of the blocked cell (y 58 -> inside by 2 m)
    corner = np.array([[5.0, 58.0], [95.0, 58.0]])
    assert not m.is_valid(corner, blocked, CELL, FRAC)
    below = np.array([[5.0, 49.0], [95.0, 49.0]])
    assert m.is_valid(below, blocked, CELL, FRAC)
    out = np.array([[5.0, 5.0], [150.0, 5.0]])
    assert not m.is_valid(out, np.zeros((10, 10), bool), CELL, FRAC)


def test_cost_ratio():
    cost = np.ones((10, 10))
    a = np.array([[5.0, 5.0], [95.0, 5.0]])
    detour = np.array([[5.0, 5.0], [50.0, 60.0], [95.0, 5.0]])
    assert m.cost_ratio(a, a, cost, CELL, FRAC) == 1.0
    assert m.cost_ratio(detour, a, cost, CELL, FRAC) > 1.0
    cost[0, 4] = np.inf
    assert m.cost_ratio(a, np.array([[5.0, 25.0], [95.0, 25.0]]), cost, CELL, FRAC) == math.inf
    assert math.isnan(m.cost_ratio(detour, a, cost, CELL, FRAC))  # expert blocked
    assert math.isnan(m.cost_ratio(a, a[:1], np.ones((10, 10)), CELL, FRAC))  # zero cost


def test_max_curvature():
    line = np.stack([np.linspace(0, 100, 20), np.zeros(20)], axis=1)
    assert m.max_curvature(line, 32) == 0.0
    R = 50.0
    th = np.linspace(0, math.pi, 200)
    arc = np.stack([R * np.cos(th), R * np.sin(th)], axis=1)
    assert abs(m.max_curvature(arc, 32) * R - 1) < 0.02
    corner = np.array([[0, 0], [50, 0], [50, 50.0]])
    gentle = np.stack([np.linspace(0, 100, 50), 5 * np.sin(np.linspace(0, math.pi, 50))], axis=1)
    assert m.max_curvature(corner, 32) > m.max_curvature(gentle, 32)
    assert m.max_curvature(np.array([[1.0, 1.0], [1.0, 1.0]]), 32) == 0.0


def _plane(angle_deg):
    rows, cols = 20, 20
    g = math.tan(math.radians(angle_deg))
    xs = (np.arange(cols) + 0.5) * CELL
    height = np.tile(xs * g, (rows, 1))
    slope = np.full((rows, cols), angle_deg)
    return slope, height


def test_slope_along():
    slope, height = _plane(20.0)
    up = np.array([[30.0, 100.0], [150.0, 100.0]])
    ms, climb = m.slope_along(up, slope, height, CELL, 0.5)
    assert ms == 20.0
    assert abs(climb - 120.0 * math.tan(math.radians(20))) < 1e-6
    ms, climb = m.slope_along(up[::-1], slope, height, CELL, 0.5)
    assert climb == 0.0


def test_mean_distance_and_distinct():
    a = np.array([[0.0, 0.0], [100.0, 0.0]])
    assert m.mean_path_distance(a, a, 16) == 0.0
    assert abs(m.mean_path_distance(a, a + [0, 7.0], 16) - 7.0) < 1e-9
    paths = [a, a + [0, 2.0], a + [0, 80.0]]
    assert m.count_distinct(paths, 5.0, 16) == 2
    assert m.count_distinct(paths, 1.0, 16) == 3
