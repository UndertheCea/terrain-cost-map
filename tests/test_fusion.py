import numpy as np
import pytest

from terrainpath.config import config_from_dict
from terrainpath.fusion import all_presets, expert_cost_map, fuse_cost, obstacle_map, preset_weights


def _grids(shape=(12, 15), seed=0):
    r = np.random.default_rng(seed)
    return r.random(shape, dtype=np.float32), r.random(shape, dtype=np.float32)


def test_flat_ground_zero_weights_is_one():
    g = np.zeros((8, 8), np.float32)
    s = np.random.default_rng(1).random((8, 8)).astype(np.float32)
    assert np.all(fuse_cost(g, s, 0.0, 0.0) == 1.0)
    assert np.all(fuse_cost(g, np.zeros_like(s), 5.0, 0.0) == 1.0)


def test_fused_ge_one_and_float32():
    g, s = _grids()
    f = fuse_cost(g, s, 3.0, 2.0)
    assert f.dtype == np.float32 and f.min() >= 1.0
    np.testing.assert_allclose(f, 1 + 3 * g + 2 * s, rtol=1e-6)


def test_nan_raises():
    g, s = _grids()
    g[0, 0] = np.nan
    with pytest.raises(ValueError):
        fuse_cost(g, s, 1.0, 1.0)


def test_bad_args_raise():
    g, s = _grids()
    with pytest.raises(ValueError):
        fuse_cost(g, s[:-1], 1.0, 1.0)
    with pytest.raises(ValueError):
        fuse_cost(g, s, -1.0, 1.0)
    with pytest.raises(ValueError):
        fuse_cost(g, s, 1.0, float("inf"))


def test_expert_inf_only_on_blocked_and_keepout():
    g, s = _grids()
    f = fuse_cost(g, s, 1.0, 1.0)
    blocked = np.zeros(f.shape, bool)
    blocked[3:6, 4:7] = True
    ko = np.zeros(f.shape, bool)
    ko[9, 9] = True
    f0, b0, k0 = f.copy(), blocked.copy(), ko.copy()
    out = expert_cost_map(f, blocked)
    assert out.dtype == np.float32
    assert np.array_equal(np.isinf(out), blocked)
    assert np.array_equal(out[~blocked], f[~blocked])
    out2 = expert_cost_map(f, blocked, ko)
    assert np.array_equal(np.isinf(out2), blocked | ko)
    assert np.array_equal(f, f0) and np.array_equal(blocked, b0) and np.array_equal(ko, k0)


def test_obstacle_map_not_inflated():
    blocked = np.zeros((11, 11), bool)
    blocked[5, 5] = True
    yy, xx = np.mgrid[:11, :11]
    inflated = (yy - 5) ** 2 + (xx - 5) ** 2 <= 9
    ko = np.zeros_like(blocked)
    ko[0, 0] = True
    b0, k0 = blocked.copy(), ko.copy()
    ob = obstacle_map(blocked, ko)
    expected = np.zeros_like(blocked)
    expected[5, 5] = expected[0, 0] = True
    assert ob.dtype == bool and np.array_equal(ob, expected)
    assert not np.array_equal(ob, inflated | ko)
    assert np.array_equal(obstacle_map(blocked), blocked)
    assert np.array_equal(blocked, b0) and np.array_equal(ko, k0)
    assert obstacle_map(blocked) is not blocked


def test_presets():
    cfg = config_from_dict({})
    names = cfg.fusion.preset_names()
    for n in names:
        assert preset_weights(cfg, n) == tuple(float(x) for x in cfg.fusion.preset(n))
    assert preset_weights(cfg, "shortest") == (0.0, 0.0)
    assert all_presets(cfg) == list(names) + ["shortest"]
    with pytest.raises(KeyError, match="shortest"):
        preset_weights(cfg, "nope")
