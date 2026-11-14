import json
import math

import numpy as np
import pytest
from PIL import Image

from terrainpath.site import (SiteError, describe_raw_site, find_heightmap_size, load_raw_site,
                              read_aerial_png)


def _world_xml(ew, ns, hr):
    return f"<sdf><world><heightmap><size>{ew} {ns} {hr}</size></heightmap></world></sdf>"


def ground_texture(side, seed):
    return np.full((side, side, 3), 90, np.uint8)


def test_16bit_flat_and_roundtrip(flat_site, make_config):
    raw = load_raw_site(flat_site.path, make_config())
    assert raw.height_bit_depth == 16
    assert raw.height_m.shape == (65, 65) and raw.height_m.dtype == np.float64
    assert np.all(raw.height_m == 0)
    assert raw.aerial.shape == (160, 160, 3) and raw.aerial.dtype == np.uint8
    assert (raw.extent_ew_m, raw.extent_ns_m, raw.height_range_m) == (80.0, 80.0, 1.0)


def test_16bit_values_roundtrip_exactly(tilted_site, make_config):
    raw = load_raw_site(tilted_site.path, make_config())
    written = np.asarray(Image.open(tilted_site.path / "mesh" / "height_map.png"))
    assert written.dtype == np.uint16
    expected = written.astype(np.float64) / 65535 * tilted_site.height_range_m
    assert np.allclose(raw.height_m, expected, rtol=1e-9, atol=0)
    assert np.array_equal(np.round(raw.height_m / raw.height_range_m * 65535).astype(np.uint16), written)
    assert len(np.unique(written)) > 60  # genuinely 16-bit data, not truncated


def test_8bit_loads(flat_site_8bit, make_config):
    raw = load_raw_site(flat_site_8bit.path, make_config())
    assert raw.height_bit_depth == 8
    assert raw.height_m.max() > 0
    written = np.asarray(Image.open(flat_site_8bit.path / "mesh" / "height_map.png"))
    assert np.allclose(raw.height_m, written / 255.0 * 10.0)


def test_tilted_rise(tilted_site, make_config):
    raw = load_raw_site(tilted_site.path, make_config())
    rise = raw.height_m[:, -1].mean() - raw.height_m[:, 0].mean()
    assert rise == pytest.approx(math.tan(math.radians(10.0)) * 80.0, abs=tilted_site.height_range_m / 65535 * 2)


def test_nonsquare_description(nonsquare_site, make_config):
    d = describe_raw_site(load_raw_site(nonsquare_site.path, make_config()))
    assert d["height_m_per_px_ew"] == pytest.approx(1.25)
    assert d["height_m_per_px_ns"] == pytest.approx(0.75)
    assert d["aerial_m_per_px_ew"] == pytest.approx(0.5) == d["aerial_m_per_px_ns"]
    assert d["aerial_real_rows_px"] == nonsquare_site.info["real_rows"] == 96
    assert d["aerial_real_cols_px"] == 160
    assert d["aerial_padding_rows_px"] == 64 and d["aerial_padding_cols_px"] == 0
    json.dumps(d)


def test_sdf_world_kind(make_site, make_config):
    s = make_site("sdfsite", np.zeros((33, 33)), 40.0, 30.0, 5.0, ground_texture(64, 0), world_kind="sdf")
    assert (s.path / "model.sdf").exists() and not list(s.path.glob("*.world"))
    raw = load_raw_site(s.path, make_config())
    assert (raw.extent_ew_m, raw.extent_ns_m, raw.height_range_m) == (40.0, 30.0, 5.0)


def test_texture_size_is_ignored(tmp_path):
    f = tmp_path / "s"
    f.mkdir()
    (f / "s.world").write_text(
        "<sdf><world><heightmap><texture><size>9</size></texture><size>12 7 3</size></heightmap>"
        "<heightmap><size>1 2 3</size></heightmap></world></sdf>")
    assert find_heightmap_size(f) == (12.0, 7.0, 3.0)
    (f / "s.world").write_text(
        "<sdf><world><heightmap><texture><size>9</size></texture></heightmap>"
        "<heightmap><size>1 2 3</size></heightmap></world></sdf>")
    assert find_heightmap_size(f) == (1.0, 2.0, 3.0)


def test_sdf_searched_before_world(tmp_path):
    f = tmp_path / "s"
    f.mkdir()
    (f / "a.world").write_text(_world_xml(1, 2, 3))
    (f / "model.sdf").write_text(_world_xml(4, 5, 6))
    assert find_heightmap_size(f) == (4.0, 5.0, 6.0)


def test_missing_aerial(flat_site, make_config):
    (flat_site.path / "mesh" / "aerial.png").unlink()
    with pytest.raises(SiteError, match="aerial"):
        load_raw_site(flat_site.path, make_config())


def test_missing_height_map(flat_site, make_config):
    (flat_site.path / "mesh" / "height_map.png").unlink()
    with pytest.raises(SiteError, match="height_map"):
        load_raw_site(flat_site.path, make_config())


def test_no_world_file(flat_site, make_config):
    (flat_site.path / "flat.world").unlink()
    with pytest.raises(SiteError, match="no model.sdf or"):
        load_raw_site(flat_site.path, make_config())


def test_world_without_size(flat_site, make_config):
    (flat_site.path / "flat.world").write_text("<sdf><world/></sdf>")
    with pytest.raises(SiteError, match="flat"):
        load_raw_site(flat_site.path, make_config())


def test_non_square_height_map(flat_site, make_config):
    Image.fromarray(np.zeros((65, 33), np.uint16)).save(flat_site.path / "mesh" / "height_map.png")
    with pytest.raises(SiteError, match="not square"):
        load_raw_site(flat_site.path, make_config())


def test_non_square_aerial(flat_site, make_config):
    Image.fromarray(np.zeros((100, 160, 3), np.uint8)).save(flat_site.path / "mesh" / "aerial.png")
    with pytest.raises(SiteError, match="not square"):
        load_raw_site(flat_site.path, make_config())


def test_colour_height_map_rejected(flat_site, make_config):
    Image.fromarray(np.zeros((65, 65, 3), np.uint8)).save(flat_site.path / "mesh" / "height_map.png")
    with pytest.raises(SiteError, match="grayscale"):
        load_raw_site(flat_site.path, make_config())


def test_rgba_aerial_and_guard_restored(tmp_path):
    rgba = np.zeros((16, 16, 4), np.uint8)
    rgba[..., 0] = 200
    rgba[..., 3] = 7
    p = tmp_path / "a.png"
    Image.fromarray(rgba, "RGBA").save(p)
    before = Image.MAX_IMAGE_PIXELS
    out = read_aerial_png(p, 12345)
    assert out.shape == (16, 16, 3) and np.all(out[..., 0] == 200)
    assert Image.MAX_IMAGE_PIXELS == before
    with pytest.raises(SiteError):
        read_aerial_png(tmp_path / "missing.png", 1000)
    assert Image.MAX_IMAGE_PIXELS == before
