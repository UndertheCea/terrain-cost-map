"""Tests for the image-writing functions in terrainpath.viz (small synthetic arrays)."""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from terrainpath import viz


def _tile(h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _height(h=48, w=64):
    yy, xx = np.mgrid[:h, :w]
    return (np.sin(xx / 5.0) + np.cos(yy / 7.0)).astype(np.float32)


def test_cost_to_rgb_blocked_colour_only_for_inf():
    cost = np.array([[1.0, 2.0, np.inf], [3.0, np.inf, 10.0], [4.0, 5.0, 6.0]])
    rgb = viz.cost_to_rgb(cost)
    assert rgb.dtype == np.uint8 and rgb.shape == (3, 3, 3)
    blocked = (rgb == np.array(viz.BLOCKED_RGB, np.uint8)).all(axis=-1)
    assert (blocked == ~np.isfinite(cost)).all()
    assert len(np.unique(rgb[~blocked].reshape(-1, 3), axis=0)) > 3  # a real gradient
    # constant / all-blocked grids do not crash
    viz.cost_to_rgb(np.full((2, 2), 4.0))
    assert (viz.cost_to_rgb(np.full((2, 2), np.inf)) == np.array(viz.BLOCKED_RGB)).all()


def test_save_cost_preview_png_and_cap(tmp_path, make_config):
    cfg = make_config()
    cost = np.random.default_rng(0).random((40, 90)) + 1
    cost[5:9, 5:9] = np.inf
    p = tmp_path / "sub" / "cost.png"
    viz.save_cost_preview(cost, p, cfg, title="t")
    img = Image.open(p)
    img.load()
    assert img.format == "PNG" and max(img.size) <= cfg.viz.preview_max_side_px


def test_preset_colors_deterministic():
    a = viz.preset_colors(["safe", "fast", "shortest", "fast"])
    b = viz.preset_colors(["shortest", "fast", "safe"])
    assert a == b and set(a) == {"safe", "fast", "shortest"}
    assert len({tuple(v) for v in a.values()}) == 3


def test_save_routes_preview(tmp_path, make_config):
    cfg = make_config()
    t = np.linspace(-0.8, 0.8, 10)
    routes = [
        {"polyline_uv": np.c_[t, t], "presets": ["safe", "fast"], "is_shortest": False},
        {"polyline_uv": np.c_[t, -t], "presets": ["shortest"], "is_shortest": True},
    ]
    p = tmp_path / "routes.png"
    viz.save_routes_preview(_tile(), routes, p, cfg, title="q")
    img = Image.open(p)
    img.load()
    assert img.format == "PNG" and max(img.size) <= cfg.viz.preview_max_side_px


def test_save_belief_preview(tmp_path, make_config):
    cfg = make_config()
    cost = np.random.default_rng(1).random((32, 48)) + 1
    cost[0, 0] = np.inf
    count = np.random.default_rng(2).integers(0, 5, (32, 48))
    p = tmp_path / "belief.png"
    viz.save_belief_preview(cost, count, p, cfg, 16)
    img = Image.open(p)
    img.load()
    assert img.format == "PNG" and max(img.size) <= cfg.viz.preview_max_side_px


def test_marked_tile_numbering_and_skipping(tmp_path, make_config):
    cfg = make_config()
    rgb, hgt = _tile(32, 48), _height(32, 48)  # 2 x 3 patches of 16 cells
    ids = [(5, 7), (4, 5), (4, 6), (9, 9), (0, 0), (4, 9)]  # origin (4, 5): local (1,2),(0,0),(0,1)
    p = tmp_path / "marked.png"
    out = viz.save_marked_tile(rgb, hgt, 0.5, 16, ids, p, cfg, tile_origin_patch=(4, 5))
    assert out == {1: (4, 5), 2: (4, 6), 3: (5, 7)}
    img = Image.open(p)
    img.load()
    assert img.format == "PNG"
    panel_w = (img.width - viz.PANEL_GAP_PX) // 2
    assert panel_w <= viz.MAX_PANEL_SIDE_PX and img.height <= viz.MAX_PANEL_SIDE_PX
    assert panel_w >= 3 * 16 * 3  # 16-cell patch >= 48 px: 48 cells wide at scale 3


def test_marked_tile_panels_and_label_placement(make_config):
    cfg = make_config()
    rgb, hgt = _tile(32, 48), _height(32, 48)
    ids = [(r, c) for r in range(2) for c in range(3)]
    a, b, num, boxes = viz._marked_panels(rgb, hgt, 0.5, 16, ids, cfg)
    assert a.size == b.size and len(num) == 6
    plain, _, _, _ = viz._marked_panels(rgb, hgt, 0.5, 16, [], cfg)
    pw = 16 * (a.width // 48)
    for n, (r, c) in num.items():
        x0, y0, x1, y1 = boxes[n]
        assert x0 >= c * pw and y0 >= r * pw          # top-left corner of its own patch
        assert x1 - x0 < 0.5 * pw and y1 - y0 < 0.5 * pw  # small relative to the patch
        cx, cy = c * pw + pw // 2, r * pw + pw // 2
        assert not (x0 <= cx <= x1 and y0 <= cy <= y1)
        assert a.getpixel((cx, cy)) == plain.getpixel((cx, cy))
    _, plain_b, _, _ = viz._marked_panels(rgb, hgt, 0.5, 16, [], cfg)
    cx, cy = pw // 2, pw // 2
    assert b.getpixel((cx, cy)) == plain_b.getpixel((cx, cy))


def test_marked_tile_with_paths(tmp_path, make_config):
    cfg = make_config()
    out = viz.save_marked_tile(_tile(32, 32), _height(32, 32), 0.5, 16, [(0, 0), (1, 1)],
                               tmp_path / "m.png", cfg, paths=[np.array([[1.0, 1.0], [10.0, 12.0]])])
    assert list(out) == [1, 2]


def _pairs(n):
    t = np.linspace(-0.5, 0.5, 5)
    return [{"id": f"p{i}", "rgb_tile": _tile(16, 16, i), "route_a": np.c_[t, t],
             "route_b": np.c_[t, -t], "label_a": f"A{i}", "label_b": f"B{i}"} for i in range(n)]


def test_blind_check_sheet(tmp_path, make_config):
    cfg = make_config({"viz": {"blind_check_n": 20}})
    pairs = _pairs(25)
    k1 = viz.make_blind_check_sheet(pairs, tmp_path / "one", cfg, np.random.default_rng(7))
    key = json.loads(k1.read_text())
    assert len(key) == 20 == cfg.viz.blind_check_n
    assert list(key) == sorted(key)
    for i in range(20):
        e = key[f"p{i}"]
        assert sorted(e.values()) == sorted([f"A{i}", f"B{i}"])
        img = Image.open(tmp_path / "one" / f"pair_p{i}.png")
        img.load()
        assert img.format == "PNG" and max(img.size) <= cfg.viz.preview_max_side_px
    assert not (tmp_path / "one" / "pair_p20.png").exists()
    assert {key[k]["left"][0] for k in key} == {"A", "B"}  # both orders occur
    k2 = viz.make_blind_check_sheet(pairs, tmp_path / "two", cfg, np.random.default_rng(7))
    assert k2.read_text() == k1.read_text()
