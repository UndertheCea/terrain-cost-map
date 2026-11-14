import hashlib
import json

import numpy as np
import pytest
from PIL import Image

import terrainpath.align as align
from terrainpath.align import (build_site_grid, cut_tiles, grid_shape, load_site_grid, run_align,
                               save_site_grid)
from terrainpath.site import load_raw_site
from terrainpath.viz import hillshade, save_alignment_preview

CELL_PER_M = 0.25 / 0.2  # default scale 0.25, cell 0.2 m


def _build(site, cfg):
    return build_site_grid(load_raw_site(site.path, cfg), cfg)


def _red_centre(grid):
    red = (grid.rgb[..., 0] > 200) & (grid.rgb[..., 1] < 60) & (grid.rgb[..., 2] < 60)
    rr, cc = np.nonzero(red)
    assert rr.size > 0
    return rr.mean(), cc.mean()


def test_marker_and_bump_coincide(nonsquare_site, make_config):
    g = _build(nonsquare_site, make_config())
    assert g.shape == (60, 100)
    r, c = np.unravel_index(np.argmax(g.height), g.height.shape)
    mr, mc = _red_centre(g)
    assert abs(r - mr) <= 1 and abs(c - mc) <= 1
    mx, my = nonsquare_site.info["marker_xy_m"]
    assert abs(c + 0.5 - mx * CELL_PER_M) <= 1.5 and abs(r + 0.5 - my * CELL_PER_M) <= 1.5
    assert g.height.dtype == np.float32 and g.rgb.dtype == np.uint8 and g.valid.dtype == bool


def test_validity_padding_triangle_isolated(nonsquare_site, make_config):
    cfg = make_config()
    raw = load_raw_site(nonsquare_site.path, cfg)
    g = build_site_grid(raw, cfg)
    v = g.valid
    assert v[10, 10] and v[30, 30]
    # gray triangle (x > 60 m and y < x - 60 m): deep inside at x = 78 m, y = 5 m
    assert not v[int(5 * CELL_PER_M), int(78 * CELL_PER_M)]
    m = raw.aerial_mpp
    for pr, pc in nonsquare_site.info["single_gray_px"]:
        assert v[int((pr + 0.5) * m * CELL_PER_M), int((pc + 0.5) * m * CELL_PER_M)]


def test_padding_rows_invalid_with_oversized_crop(make_site, make_config):
    # 80 x 40 m site in a 160 px aerial image (0.5 m/px): rows 80.. are padding
    from conftest import ground_texture
    img = ground_texture(160, 9)
    img[80:] = 128
    site = make_site("padded", np.zeros((17, 17)), 80.0, 40.0, 1.0, img)
    cfg = make_config()
    raw = load_raw_site(site.path, cfg)
    assert raw.aerial_real_rows == 80
    g = build_site_grid(raw, cfg)
    assert g.shape == (50, 100) and g.valid.all()
    # the padding is invalid when it is inside the processed grid: fake a taller extent through the raw object
    import dataclasses
    tall = dataclasses.replace(raw, extent_ns_m=80.0)
    gt = build_site_grid(tall, cfg)
    assert gt.shape == (100, 100)
    assert gt.valid[:49].all() and not gt.valid[52:].any()


def test_enlarging_validity(nonsquare_site, make_config):
    cfg = make_config({"scale": {"xy": 1.0, "z": 1.0}, "grid": {"cell_size_m": 0.4, "max_cells_per_side": 8192}})
    g = _build(nonsquare_site, cfg)
    assert g.shape == (120, 200)  # 0.4 m cells over 0.5 m pixels: enlarging
    assert g.valid[25, 25] and not g.valid[12, 195]


def test_size_cap_and_scale(nonsquare_site, make_config):
    with pytest.raises(ValueError) as e:
        grid_shape(15000, 11000, None, 0.25, 0.2, 8192)
    msg = str(e.value)
    assert "18750" in msg and "crop_m" in msg and "scale.xy" in msg
    with pytest.raises(ValueError, match="crop"):
        grid_shape(80, 48, [0, 0, 100, 40], 0.25, 0.2, 8192)
    assert grid_shape(80, 48, None, 0.25, 0.2, 8192) == (60, 100)
    assert grid_shape(80, 48, None, 0.5, 0.2, 8192) == (120, 200)
    assert grid_shape(80, 48, [10, 10, 50, 30], 0.25, 0.2, 8192) == (25, 50)
    cfg = make_config({"scale": {"xy": 0.5, "z": 0.5}})
    assert _build(nonsquare_site, cfg).shape == (120, 200)
    with pytest.raises(ValueError, match="scale"):
        _build(nonsquare_site, make_config({"grid": {"max_cells_per_side": 50}}))


def test_scale_z_linear_and_slope(tilted_site, make_config):
    a = _build(tilted_site, make_config({"scale": {"z": 0.25}}))
    b = _build(tilted_site, make_config({"scale": {"z": 0.5}}))
    np.testing.assert_allclose(b.height, 2 * a.height, rtol=1e-5, atol=1e-6)
    slope = np.degrees(np.arctan((a.height[30, 60] - a.height[30, 40]) / (20 * 0.2)))
    assert slope == pytest.approx(10.0, abs=0.3)


def test_crop(nonsquare_site, make_config):
    crop = [20.0, 8.0, 52.0, 32.0]
    g = _build(nonsquare_site, make_config({"site": {"crop_m": crop}}))
    assert g.shape == (30, 40)
    assert g.valid.all()
    r, c = np.unravel_index(np.argmax(g.height), g.height.shape)
    mx, my = nonsquare_site.info["marker_xy_m"]
    assert abs(c + 0.5 - (mx - crop[0]) * CELL_PER_M) <= 1.5
    assert abs(r + 0.5 - (my - crop[1]) * CELL_PER_M) <= 1.5
    mr, mc = _red_centre(g)
    assert abs(r - mr) <= 1 and abs(c - mc) <= 1


def _blocks_site(make_site, side=64, blk=8):
    rng = np.random.default_rng(0)
    colours = rng.integers(10, 250, (side // blk, side // blk, 3), dtype=np.uint8)
    img = np.kron(colours, np.ones((blk, blk, 1), np.uint8))
    return make_site("blocks", np.zeros((33, 33)), 32.0, 32.0, 1.0, img), colours  # 0.5 m/px, 4 m blocks


def test_shrinking_averages_and_enlarging(make_site, make_config):
    site, colours = _blocks_site(make_site)
    unit = {"scale": {"xy": 1.0, "z": 1.0}}
    g = _build(site, make_config({**unit, "grid": {"cell_size_m": 1.0}}))  # shrinking, 2 px per cell
    assert g.shape == (32, 32)
    np.testing.assert_array_equal(g.rgb[0], np.repeat(colours[0], 4, axis=0))
    g2 = _build(site, make_config({**unit, "grid": {"cell_size_m": 3.0}}))  # cells straddle block edges
    assert g2.shape == (10, 10)
    np.testing.assert_array_equal(g2.rgb[0, 0], colours[0, 0])  # [0, 3) m is inside block 0
    want = colours[0, 0] / 3.0 + 2.0 * colours[0, 1].astype(float) / 3.0  # [3, 6) m: 1 m block 0, 2 m block 1
    assert np.all(np.abs(g2.rgb[0, 1].astype(float) - want) <= 1.0)
    g3 = _build(site, make_config({**unit, "grid": {"cell_size_m": 0.25}}))  # enlarging
    assert g3.shape == (128, 128) and g3.valid.all()
    assert g3.rgb[40, 40].tolist() == colours[2, 2].tolist()  # 10.1 m -> block 2


def test_cut_tiles():
    v = np.ones((10, 12), bool)
    v[0, 7] = False
    t = cut_tiles(v, 4, 2)
    assert [x["tile_id"] for x in t] == [
        "t00000_00000", "t00000_00002", "t00000_00008",
        "t00002_00000", "t00002_00002", "t00002_00004", "t00002_00006", "t00002_00008",
        "t00004_00000", "t00004_00002", "t00004_00004", "t00004_00006", "t00004_00008",
        "t00006_00000", "t00006_00002", "t00006_00004", "t00006_00006", "t00006_00008"]
    assert t[0] == {"tile_id": "t00000_00000", "row0": 0, "col0": 0, "size": 4}
    assert cut_tiles(np.ones((3, 3), bool), 4, 2) == []


def test_save_load_roundtrip_and_mmap(nonsquare_site, make_config, tmp_path):
    cfg = make_config()
    g = _build(nonsquare_site, cfg)
    tiles = cut_tiles(g.valid, 16, 8)
    save_site_grid(g, tiles, tmp_path / "out", cfg, [r"C:\abs\path\a.world", "height_map.png"])
    g2, t2 = load_site_grid(tmp_path / "out")
    assert isinstance(g2.height, np.memmap) and isinstance(g2.rgb, np.memmap) and isinstance(g2.valid, np.memmap)
    np.testing.assert_array_equal(g.height, g2.height)
    np.testing.assert_array_equal(g.rgb, g2.rgb)
    np.testing.assert_array_equal(g.valid, g2.valid)
    assert t2 == tiles and g2.name == g.name and g2.cell_size == g.cell_size and g2.meta == g.meta
    text = (tmp_path / "out" / "align.meta.json").read_text()
    meta = json.loads(text)
    assert meta["input_files"] == ["a.world", "height_map.png"]
    assert "C:" not in text and set(meta["config"]) == {"site", "scale", "grid", "validity", "align", "tiles"}
    gm = meta["grid_meta"]
    assert gm["source height samples span N grid cells east-west"] == pytest.approx(80 / 64 * 0.25 / 0.2)
    assert gm["aerial pixel size in grid cells"] == pytest.approx(0.5 * 0.25 / 0.2)
    assert gm["grid_shape"] == [60, 100]


def _digests(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def test_run_align_reruns(nonsquare_site, make_config, tmp_path, monkeypatch):
    cfg = make_config()
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    run_align(nonsquare_site.path, out1, cfg)
    run_align(nonsquare_site.path, out2, cfg)
    assert _digests(out1) == _digests(out2)
    assert (out1 / "align_preview.png").is_file()

    def boom(*a, **k):
        raise AssertionError("should have skipped")

    monkeypatch.setattr(align, "build_site_grid", boom)
    g, tiles = run_align(nonsquare_site.path, out1, cfg)
    assert g.shape == (60, 100)
    with pytest.raises(AssertionError):
        run_align(nonsquare_site.path, out1, cfg, force=True)
    with pytest.raises(AssertionError):  # changed config reruns
        run_align(nonsquare_site.path, out1, make_config({"scale": {"xy": 0.5, "z": 0.5}}))
    monkeypatch.undo()
    before = _digests(out1)
    run_align(nonsquare_site.path, out1, cfg, force=True)
    assert _digests(out1) == before


def test_hillshade_and_preview(nonsquare_site, make_config, tmp_path):
    h = np.tile(np.arange(20, dtype=np.float32), (20, 1)) * 0.1  # rises east
    west = hillshade(h, 1.0, 270, 45)  # light from the west lights an east-rising slope
    east = hillshade(h, 1.0, 90, 45)
    assert west.dtype == np.float32 and west.min() >= 0 and west.max() <= 1
    assert west[10, 10] > east[10, 10]
    assert hillshade(np.zeros((5, 5)), 1.0, 315, 45)[2, 2] == pytest.approx(np.sin(np.radians(45)), abs=1e-6)
    cfg = make_config({"viz": {"preview_max_side_px": 64}})
    g = _build(nonsquare_site, cfg)
    save_alignment_preview(g, tmp_path / "p.png", cfg)
    with Image.open(tmp_path / "p.png") as im:
        assert im.format == "PNG" and max(im.size) <= 64 and im.size[0] > im.size[1]
