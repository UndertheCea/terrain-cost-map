"""Synthetic site fixtures, written in the generator's own layout under ``tmp_path / "sites"``.

Layout: ``<root>/<name>/<name>.world`` (or ``model.sdf``), ``<root>/<name>/mesh/height_map.png``,
``<root>/<name>/mesh/aerial.png``.

API
---
``SyntheticSite`` (dataclass): ``root`` (the sites dir containing the site folder), ``name``,
``path`` (site folder), ``extent_ew_m``, ``extent_ns_m``, ``height_range_m`` (UNSCALED metres),
``info`` (dict of fixture-specific ground truth).

``make_site(name, height01, extent_ew_m, extent_ns_m, height_range_m, aerial,
bit_depth=16, world_kind="world") -> SyntheticSite``: ``height01`` square float array in
[0, 1] (PNG value round(h * (2**bit_depth - 1))); ``aerial`` uint8 [S, S, 3];
``world_kind`` "world" or "sdf".

``ground_texture(side, seed)``: noisy green/brown uint8 [side, side, 3], never exact gray.

``make_config(overrides=None, sites_dir=None, data_dir=None)``: ``config_from_dict(TEST_BASE,
overrides)`` with small-site settings (tiles 64/32, 6 queries, 200 resamples, preview 256);
sites_dir/data_dir go into ``paths``. Default scale 0.25, cell 0.2 m otherwise.

Geometry: height pixel (r, c) is at X = c*EW/(side-1), Y = r*NS/(side-1); aerial pixel (r, c)
has centre ((c+.5)m, (r+.5)m), m = max(EW, NS)/S. With defaults 80 m unscaled = 100 cells.

Fixtures (each a SyntheticSite): ``flat_site`` (80x80 m, height 65, aerial 160, height 0, range 1);
``tilted_site`` (plane rising east, info["angle_deg"]=10); ``wall_site`` (N-S wall x 38..42 m,
8 m high, gap y 34..46 m; info wall_x_m, gap_y_m); ``nonsquare_site`` (80x48 m, gray padding rows,
gray NE triangle, 3 isolated gray pixels, red marker + height bump at (30.25, 20.25) m; info
marker_xy_m, gray_triangle, single_gray_px, real_rows); ``stripe_site`` (flat + info["make_stripe"]
(grid_shape, path) -> path writing a float32 0..1 .npy with a cheap 0.0 stripe at 45..55 % of rows);
``flat_site_8bit`` (8-bit gentle ramp). ``make_site`` and ``make_config`` are factory fixtures.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from terrainpath.config import config_from_dict

TEST_BASE = {
    "tiles": {"size_cells": 64, "stride_cells": 32},
    "expert": {"queries_per_tile": 6},
    "belief": {"n_resamples": 200},
    "viz": {"preview_max_side_px": 256},
}


def test_config(overrides=None, sites_dir=None, data_dir=None):
    paths = {}
    if sites_dir is not None:
        paths["sites_dir"] = str(sites_dir)
    if data_dir is not None:
        paths["data_dir"] = str(data_dir)
    layers = [TEST_BASE]
    if paths:
        layers.append({"paths": paths})
    if overrides:
        layers.append(overrides)
    return config_from_dict(*layers)


@pytest.fixture
def make_config():
    return test_config


@dataclass
class SyntheticSite:
    root: Path
    name: str
    path: Path
    extent_ew_m: float
    extent_ns_m: float
    height_range_m: float
    info: dict = field(default_factory=dict)


def ground_texture(side, seed):
    rng = np.random.default_rng(seed)
    coarse = rng.random((side // 8 + 2, side // 8 + 2))
    mix = np.kron(coarse, np.ones((8, 8)))[:side, :side][..., None]
    green = np.array([70, 120, 55], float)
    brown = np.array([120, 95, 65], float)
    img = green * (1 - mix) + brown * mix + rng.normal(0, 6, (side, side, 3))
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    gray = np.all(img == 128, axis=-1)
    img[gray] = (129, 128, 127)
    return img


def _world_xml(ew, ns, hr):
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <world name="synthetic">
    <model name="terrain">
      <static>true</static>
      <link name="link">
        <visual name="visual">
          <geometry>
            <heightmap>
              <texture><diffuse>file://mesh/aerial.png</diffuse><size>{ew:g}</size></texture>
              <uri>file://mesh/height_map.png</uri>
              <size>{ew:.10g} {ns:.10g} {hr:.10g}</size>
              <pos>0 0 0</pos>
            </heightmap>
          </geometry>
        </visual>
        <collision name="collision">
          <geometry>
            <heightmap>
              <uri>file://mesh/height_map.png</uri>
              <size>{ew:.10g} {ns:.10g} {hr:.10g}</size>
              <pos>0 0 0</pos>
            </heightmap>
          </geometry>
        </collision>
      </link>
    </model>
  </world>
</sdf>
"""


@pytest.fixture
def make_site(tmp_path):
    root = tmp_path / "sites"

    def _make(name, height01, extent_ew_m, extent_ns_m, height_range_m, aerial,
              bit_depth=16, world_kind="world"):
        folder = root / name
        (folder / "mesh").mkdir(parents=True, exist_ok=True)
        fname = "model.sdf" if world_kind == "sdf" else f"{name}.world"
        (folder / fname).write_text(_world_xml(extent_ew_m, extent_ns_m, height_range_m), encoding="utf-8")
        h = np.clip(np.asarray(height01, float), 0.0, 1.0)
        top = 2 ** bit_depth - 1
        vals = np.round(h * top).astype(np.uint16 if bit_depth == 16 else np.uint8)
        Image.fromarray(vals).save(folder / "mesh" / "height_map.png")
        Image.fromarray(np.asarray(aerial, np.uint8), "RGB").save(folder / "mesh" / "aerial.png")
        return SyntheticSite(root, name, folder, float(extent_ew_m), float(extent_ns_m),
                             float(height_range_m), {})

    return _make


def _height_grid(side, ew, ns, fn):
    r, c = np.mgrid[0:side, 0:side].astype(float)
    return fn(c * ew / (side - 1), r * ns / (side - 1))


def _aerial_centres(side, ew, ns):
    m = max(ew, ns) / side
    r, c = np.mgrid[0:side, 0:side].astype(float)
    return (c + 0.5) * m, (r + 0.5) * m, m


@pytest.fixture
def flat_site(make_site):
    return make_site("flat", np.zeros((65, 65)), 80.0, 80.0, 1.0, ground_texture(160, 1))


@pytest.fixture
def flat_site_8bit(make_site):
    h = _height_grid(65, 80.0, 80.0, lambda X, Y: 0.1 * X / 80.0)
    return make_site("flat8", h, 80.0, 80.0, 10.0, ground_texture(160, 2), bit_depth=8)


@pytest.fixture
def tilted_site(make_site):
    ang = 10.0
    rng_m = float(np.tan(np.radians(ang)) * 80.0)
    h = _height_grid(65, 80.0, 80.0, lambda X, Y: np.tan(np.radians(ang)) * X / rng_m)
    site = make_site("tilted", h, 80.0, 80.0, rng_m, ground_texture(160, 3))
    site.info["angle_deg"] = ang
    return site


@pytest.fixture
def wall_site(make_site):
    def fn(X, Y):
        wall = (X >= 38) & (X <= 42)
        gap = (Y >= 34) & (Y <= 46)
        return np.where(wall & ~gap, 1.0, 0.0)

    site = make_site("wall", _height_grid(129, 80.0, 80.0, fn), 80.0, 80.0, 8.0, ground_texture(160, 4))
    site.info.update(wall_x_m=(38, 42), gap_y_m=(34, 46))
    return site


@pytest.fixture
def nonsquare_site(make_site):
    ew, ns, S = 80.0, 48.0, 160
    px, py, m = _aerial_centres(S, ew, ns)
    aerial = ground_texture(S, 5)
    real_rows = int(round(ns / m))
    tri = (px > 60) & (py < (px - 60))
    aerial[tri] = 128
    single = [(20, 20), (60, 100), (80, 40)]
    for r, c in single:
        assert not tri[r, c]
        aerial[r, c] = 128
    mx, my = 30.25, 20.25
    mc, mr = int(mx / m), int(my / m)
    aerial[mr - 1:mr + 2, mc - 1:mc + 2] = (255, 0, 0)
    aerial[real_rows:, :] = 128

    def fn(X, Y):
        return 2.0 * np.exp(-((X - mx) ** 2 + (Y - my) ** 2) / (2 * 2.0 ** 2))

    h = _height_grid(65, ew, ns, fn) / 2.0
    site = make_site("nonsquare", h, ew, ns, 2.0, aerial)
    site.info.update(marker_xy_m=(mx, my), single_gray_px=single, real_rows=real_rows,
                     gray_triangle="north-east corner: x > 60 m and y < (x - 60) m")
    return site


@pytest.fixture
def stripe_site(make_site):
    site = make_site("stripe", np.zeros((65, 65)), 80.0, 80.0, 1.0, ground_texture(160, 6))

    def make_stripe(grid_shape, path):
        rows, cols = grid_shape
        arr = np.ones((rows, cols), np.float32)
        arr[int(round(0.45 * rows)):int(round(0.55 * rows)), :] = 0.0
        np.save(path, arr)
        return path

    site.info["make_stripe"] = make_stripe
    return site
