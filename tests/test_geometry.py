from dataclasses import replace

import numpy as np
import pytest

from terrainpath import geometry
from terrainpath.config import Config
from terrainpath.geometry import (blocked_mask, geometry_cost, inflate_mask, run_geometry,
                                  slope_map, step_map)

KART = Config().kart


@pytest.mark.parametrize("deg", [5, 10, 25])
@pytest.mark.parametrize("direction", [(1.0, 0.0), (0.6, 0.8)])
def test_plane_slope(deg, direction):
    c = 0.2
    r, q = np.mgrid[0:60, 0:60] * c
    g = np.tan(np.radians(deg))
    h = g * (direction[0] * q + direction[1] * r)
    s = slope_map(h, c)
    assert s.dtype == np.float32
    assert np.abs(s[2:-2, 2:-2] - deg).max() < 0.5


def test_scale_invariance():
    c, s = 0.2, 3.7
    r, q = np.mgrid[0:50, 0:50]
    x, y = q * c, r * c
    z = np.sin(x / 1.3) * np.cos(y / 2.1) + 0.1 * x
    a = slope_map(z, c)
    b = slope_map(z * s, c * s)
    assert np.allclose(a, b, atol=1e-3)


@pytest.mark.parametrize("radius,cell", [(0.4, 0.2), (1.0, 0.2), (0.5, 0.25)])
def test_inflate_disc(radius, cell):
    m = np.zeros((41, 41), bool)
    m[20, 20] = True
    out = inflate_mask(m, radius, cell)
    n = int(radius / cell) + 2
    exp = sum(1 for dr in range(-n, n + 1) for dc in range(-n, n + 1)
              if (dr * dr + dc * dc) * cell ** 2 <= radius ** 2 + 1e-9)
    assert out.dtype == bool and out.sum() == exp
    rr, cc = np.nonzero(out)
    assert (((rr - 20) ** 2 + (cc - 20) ** 2) * cell ** 2 <= radius ** 2 + 1e-9).all()
    k = int(np.floor(radius / cell)) + 1
    assert not out[20, 20 + k]


def test_inflate_zero_copy():
    m = np.zeros((5, 5), bool)
    m[2, 2] = True
    out = inflate_mask(m, 0.0, 0.2)
    assert (out == m).all() and out is not m


def test_step_map_single_cell():
    h = np.zeros((5, 5), np.float32)
    h[2, 2] = 0.3
    s = step_map(h)
    assert s.dtype == np.float32
    assert s[2, 2] == pytest.approx(0.3)
    assert s[2, 3] == pytest.approx(0.3)
    assert s[1, 1] == pytest.approx(0.3 / np.sqrt(2))  # diagonal neighbour: per cell length
    assert s[0, 0] == 0 and s[0, 2] == 0
    assert step_map(np.ones((4, 4)))[0, 0] == 0


@pytest.mark.parametrize("direction", [(1.0, 0.0), (0.0, 1.0), (0.7071068, 0.7071068), (0.6, 0.8)])
def test_step_does_not_override_slope_limit(direction):
    """Smooth ground under the slope limit is never blocked by the step limit (spec note N1),
    whichever way it faces; ground over the slope limit is blocked."""
    c = Config().grid.cell_size_m
    assert geometry.step_limit_as_slope_deg(KART.max_step_m, c) > KART.max_slope_deg
    r, q = np.mgrid[0:40, 0:40] * c
    valid = np.ones((40, 40), bool)
    for deg, expect_blocked in ((KART.max_slope_deg - 1.0, False), (KART.max_slope_deg + 3.0, True)):
        h = np.tan(np.radians(deg)) * (direction[0] * q + direction[1] * r)
        slope, step = slope_map(h, c), step_map(h)
        assert step.max() <= np.tan(np.radians(deg)) * c * 1.0001
        b = blocked_mask(slope, step, valid, KART)
        assert bool(b[2:-2, 2:-2].all()) is expect_blocked
        assert bool(b[2:-2, 2:-2].any()) is expect_blocked


def test_blocked_mask():
    slope = np.array([[0, 10, 25, 5]], np.float32)
    step = np.array([[0, 0, 0, 0.5]], np.float32)
    valid = np.array([[True, False, True, True]])
    b = blocked_mask(slope, step, valid, KART)
    assert b.dtype == bool
    assert b.tolist() == [[False, True, True, True]]


def test_geometry_cost():
    lim = KART.max_slope_deg
    slope = np.array([0, lim / 2, lim, lim * 2, 5], np.float32)
    step = np.array([0, 0, 0, 0, KART.max_step_m * 2], np.float32)
    c = geometry_cost(slope, step, KART, 2.0)
    assert c.dtype == np.float32
    assert c[0] == 0
    assert c[1] == pytest.approx(0.25)
    assert c[2] == 1 and c[3] == 1 and c[4] == 1
    assert c.min() >= 0 and c.max() <= 1


def _write_inputs(folder):
    folder.mkdir(parents=True, exist_ok=True)
    r, q = np.mgrid[0:40, 0:40]
    h = (0.3 * q * 0.2 + 0.5 * np.sin(r / 5.0)).astype(np.float32)
    valid = np.ones(h.shape, bool)
    valid[5:8, 5:8] = False
    np.save(folder / "height.npy", h)
    np.save(folder / "valid.npy", valid)


def test_run_geometry(tmp_path, monkeypatch):
    cfg = Config()
    d = tmp_path / "site"
    _write_inputs(d)
    res = run_geometry(d, cfg)
    for n in geometry.OUTPUT_FILES + (geometry.META_NAME,):
        assert (d / n).exists()
    assert res["slope_deg"].dtype == np.float32 and res["blocked"].dtype == bool
    assert res["blocked_inflated"].sum() >= res["blocked"].sum() > 0
    assert set(res["summary"]) >= {"share_blocked", "share_blocked_inflated",
                                   "slope_deg_percentiles", "max_step_m"}

    calls = []
    orig = geometry.slope_map
    monkeypatch.setattr(geometry, "slope_map", lambda *a: calls.append(1) or orig(*a))
    res2 = run_geometry(d, cfg)
    assert res2["skipped"] is True and not calls

    cfg2 = replace(cfg, kart=replace(cfg.kart, max_slope_deg=10))
    run_geometry(d, cfg2)
    assert len(calls) == 1
    run_geometry(d, cfg2)
    assert len(calls) == 1
    run_geometry(d, cfg2, force=True)
    assert len(calls) == 2


def test_byte_identical(tmp_path):
    cfg = Config()
    out = []
    for name in ("a", "b"):
        d = tmp_path / name
        _write_inputs(d)
        run_geometry(d, cfg)
        out.append({n: (d / n).read_bytes() for n in geometry.OUTPUT_FILES + (geometry.META_NAME,)})
    assert out[0] == out[1]
