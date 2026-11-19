"""Elevation-raster sites (site.load_dem_site) and the window scan (scan.py)."""
import json

import numpy as np
import pytest
from PIL import Image

from terrainpath import scan as S
from terrainpath import terrain as T
from terrainpath.align import _shape_for, resample_height, validity_mask
from terrainpath.config import config_from_dict
from terrainpath.site import SiteError, describe_raw_site, is_dem_site, load_raw_site

NODATA = -9999.0


def _bumpy(side=129, seed=0):
    """Flat ground with a few mounds steep enough (about 27 degrees) to be obstacles."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:side, 0:side].astype(np.float64)
    h = 100.0 + 0.02 * x
    for _ in range(7):
        cx, cy = rng.uniform(15, side - 15, 2)
        h += 5.0 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 6.0 ** 2))
    return h.astype(np.float32)


def _dem_site(root, name, dem, pixel_m=1.0):
    folder = root / name
    folder.mkdir(parents=True)
    Image.fromarray(np.asarray(dem, np.float32), mode="F").save(folder / "dem.tif")
    ext = (dem.shape[0] - 1) * pixel_m
    (folder / "dem.json").write_text(json.dumps({"extent_ew_m": ext, "extent_ns_m": ext, "pixel_m": pixel_m,
                                                 "nodata": NODATA}), encoding="utf-8")
    return folder


def _cfg(sites, data, **scan):
    base = {"window_cells": 80, "stride_cells": 40, "tile_cells": 128, "workers": 1, "free_share_min": 0.3,
            "free_share_max": 0.97, "min_connected_share": 0.5, "max_patch_share": 0.5, "max_detour_p90": 2.5,
            "n_pairs": 60, "n_sources": 4, "top_k": 3, "open_top_k": 1, "preview_stride": 4}
    return config_from_dict({"paths": {"sites_dir": str(sites), "data_dir": str(data)},
                             "scale": {"xy": 0.125, "z": 0.125}, "grid": {"cell_size_m": 0.05},
                             "tiles": {"size_cells": 64, "stride_cells": 64}, "viz": {"preview_max_side_px": 256},
                             "scan": {**base, **scan}})


# ------------------------------------------------------------------ elevation-raster sites

def test_dem_site_loads_as_a_site_without_aerial(tmp_path):
    dem = _bumpy(65)
    folder = _dem_site(tmp_path, "hill", dem)
    assert is_dem_site(folder)
    raw = load_raw_site(folder, config_from_dict())
    assert not raw.has_aerial and raw.height_m.shape == (65, 65)
    assert raw.extent_ew_m == 64.0 and raw.height_mpp_ew == 1.0
    assert np.allclose(raw.height_m, dem.astype(np.float64) - dem.min(), atol=1e-4)   # above the lowest point
    assert raw.height_range_m == pytest.approx(float(dem.max() - dem.min()), abs=1e-4)
    assert raw.aerial.shape == (64, 64, 3) and raw.aerial_mpp == 1.0
    assert not np.any(np.all(raw.aerial == 128, axis=-1))       # relief is never the "no ground" gray
    assert describe_raw_site(raw)["has_aerial"] is False


def test_dem_nodata_is_not_ground(tmp_path):
    dem = _bumpy(65)
    dem[20:40, 10:30] = NODATA
    raw = load_raw_site(_dem_site(tmp_path, "hole", dem), config_from_dict())
    assert raw.height_m.min() == 0.0                            # the hole does not drag the floor down
    cfg = config_from_dict({"scale": {"xy": 1.0, "z": 1.0}, "grid": {"cell_size_m": 1.0}})
    valid = validity_mask(raw, _shape_for(raw, cfg), cfg)
    assert not valid[21:39, 11:29].any() and valid[:15].all() and valid[45:].all()


def test_dem_site_errors(tmp_path):
    folder = _dem_site(tmp_path, "bad", _bumpy(33)[:, :20])
    with pytest.raises(SiteError, match="square"):
        load_raw_site(folder, config_from_dict())
    (folder / "dem.tif").unlink()
    with pytest.raises(SiteError, match="missing dem.tif"):
        load_raw_site(folder, config_from_dict())


# ------------------------------------------------------------------ window measures

def test_block_counts_and_window_sums():
    m = np.zeros((8, 12), bool)
    m[0:2, 0:2] = True
    m[4:8, 8:12] = True
    b = S.block_counts(m, 4)
    assert b.tolist() == [[4, 0, 0], [0, 0, 16]]
    assert S.window_sums(b, 2).tolist() == [[4, 16]]
    assert S.window_sums(b, 1).tolist() == b.tolist()


def test_route_detours():
    rng = np.random.default_rng(0)
    open_field = np.ones((60, 60), bool)
    d = S.route_detours(open_field, 50, 5, 0.4, rng)
    assert len(d) == 50 and np.allclose(d, 1.0)                 # a clear straight route is exactly 1
    wall = open_field.copy()
    wall[:57, 29:31] = False                                    # a wall from the top edge, a gap at the bottom
    d = S.route_detours(wall, 200, 8, 0.4, rng)
    assert len(d) == 200 and d.min() >= 1.0 - 1e-9
    assert (d > 1.1).mean() > 0.3 and d.max() > 2.0             # pairs across it go round by the gap
    split = open_field.copy()
    split[:, 20:22] = False
    assert np.isinf(S.route_detours(split, 50, 5, 0.4, rng)).any()   # not one region: some goals unreachable
    assert len(S.route_detours(np.zeros((10, 10), bool), 10, 2, 0.4, rng)) == 0
    assert len(S.route_detours(np.ones((1, 3), bool), 10, 2, 0.99, rng)) == 0   # no goal far enough


def test_window_measures_and_shapes():
    sc = config_from_dict({"scan": {"n_pairs": 60, "n_sources": 4}}).scan
    rng = np.random.default_rng(1)
    free = np.ones((60, 60), bool)
    free[:, 20:22] = False                                      # no gap: the larger side is 38 of 58 columns
    label = np.full((60, 60), T.TRAVERSABLE, np.uint8)
    label[10:40, 40:55] = T.SLOPE                               # one block of 450 cells
    label[50:52, 0:5] = T.STEP
    m = S.window_measures(free, label, sc, rng)
    assert m["connected_share"] == pytest.approx(38 / 58)
    assert m["patch_share"] == pytest.approx(450 / 3600)
    assert m["pairs"] == 60 and m["bend_share"] == 0.0
    assert m["detour_median"] == pytest.approx(1.0) and m["detour_p90"] == pytest.approx(1.0)
    assert set(S.window_measures(free, label, sc, rng, routes=False)) == {"connected_share", "patch_share"}
    assert S.largest_patch_share(np.zeros((5, 5), bool)) == 0.0
    y, x = np.mgrid[0:20, 0:20].astype(float)
    assert S.hill_m(0.3 * x - 0.1 * y + 5.0) == pytest.approx(0.0, abs=1e-9)      # a tilted plane has no hill
    bump = 0.3 * x + 2.0 * np.exp(-((x - 10) ** 2 + (y - 10) ** 2) / 8.0)
    bump[0, 0] = np.nan
    assert 1.5 < S.hill_m(bump) < 2.5


def test_window_kind_and_passes():
    sc = config_from_dict().scan
    base = {"unknown_share": 0.0, "hill_m": 0.5, "connected_share": 1.0, "patch_share": 0.05, "pairs": 100,
            "detour_median": 1.1, "detour_p90": 1.5}
    assert S.window_kind({**base, "free_share": 0.8, "obstacle_share": 0.1}, sc) == "obstacles"
    assert S.window_kind({**base, "free_share": 0.6, "obstacle_share": 0.3}, sc) is None      # too blocked
    assert S.window_kind({**base, "free_share": 0.99, "obstacle_share": 0.01}, sc) is None    # open but flat
    assert S.window_kind({**base, "free_share": 0.99, "obstacle_share": 0.01, "hill_m": 2.0}, sc) == "open"
    assert S.window_kind({**base, "free_share": 0.8, "obstacle_share": 0.1, "unknown_share": 0.01}, sc) is None
    ob = {**base, "kind": "obstacles"}
    assert S.window_passes(ob, sc)
    assert not S.window_passes({**ob, "patch_share": 0.2}, sc)          # one block covers too much
    assert not S.window_passes({**ob, "detour_p90": 2.5}, sc)           # a wall or ditch cuts the map
    assert not S.window_passes({**ob, "connected_share": 0.8}, sc)
    assert S.window_passes({**base, "kind": "open", "patch_share": 1.0, "detour_p90": 9.0}, sc)
    assert not S.window_passes({**base, "kind": None}, sc)


def test_pick_windows_obstacle_maps_then_open_maps_without_overlap():
    ob, op = {"passes": True, "kind": "obstacles"}, {"passes": True, "kind": "open"}
    w = [{**ob, "row": 0, "col": 0, "bend_share": 0.5},
         {**ob, "row": 0, "col": 40, "bend_share": 0.9},         # overlaps the first
         {**ob, "row": 0, "col": 80, "bend_share": 0.7},         # touches the second: no overlap
         {**ob, "row": 80, "col": 0, "bend_share": 1.0, "passes": False},
         {**ob, "row": 80, "col": 80, "bend_share": 0.1},
         {**op, "row": 160, "col": 0, "hill_m": 1.0},
         {**op, "row": 160, "col": 80, "hill_m": 3.0},
         {**op, "row": 80, "col": 120, "hill_m": 9.0}]           # overlaps an obstacle map picked first
    got = S.pick_windows(w, 80, 3)
    assert [(p["row"], p["col"]) for p in got] == [(0, 40), (80, 80)]
    assert [(p["row"], p["col"]) for p in S.pick_windows(w, 40, 2)] == [(0, 40), (0, 80)]
    got = S.pick_windows(w, 80, 3, open_top_k=1)
    assert [(p["row"], p["col"]) for p in got] == [(0, 40), (80, 80), (160, 80)]
    assert S.candidate_name("UCSD", {"row": 1440, "col": 800}) == "UCSD_r1440_c0800"


# ------------------------------------------------------------------ whole scan

@pytest.fixture(scope="module")
def scanned(tmp_path_factory):
    root = tmp_path_factory.mktemp("scan")
    _dem_site(root / "sites", "bumps", _bumpy(129))
    cfg = _cfg(root / "sites", root / "data")
    lines = []
    res = S.run_scan("bumps", cfg, log=lines.append)
    return root, cfg, res, lines


def test_tiles_match_one_pass_over_the_site(scanned):
    root, cfg, res, _ = scanned
    raw = load_raw_site(root / "sites" / "bumps", cfg)
    shape = _shape_for(raw, cfg)
    assert shape == (320, 320) == tuple(res["grid_shape"])
    tm = T.classify(resample_height(raw, shape, cfg), np.ones(shape, bool), cfg.grid.cell_size_m, cfg.terrain)
    folder = root / "data" / "scan" / "bumps"
    label = np.load(folder / "label.npy")
    # 9 tiles of 128 cells with margins: the same labels and free cells as one pass
    assert np.mean(label != tm.label) < 1e-4
    assert np.mean(np.load(folder / "free.npy") != T.robot_free(tm, cfg.terrain.robot_width_m)) < 1e-4
    assert {int(v) for v in np.unique(label)} >= {T.TRAVERSABLE, T.SLOPE}
    small = np.load(folder / "ground_small.npy")
    assert small.shape == (80, 80) and np.allclose(small, tm.ground[::4, ::4], atol=1e-4)


def test_windows_picks_and_candidates(scanned):
    root, cfg, res, lines = scanned
    folder = root / "data" / "scan" / "bumps"
    meta = json.loads((folder / "scan.json").read_text(encoding="utf-8"))
    assert len(meta["windows"]) == 7 * 7 and (folder / "scan_overview.png").is_file()
    picked = res["picked"]
    assert 1 <= len(picked) <= 3
    ob = [p for p in picked if p["kind"] == "obstacles"]
    assert [p["bend_share"] for p in ob] == sorted((p["bend_share"] for p in ob), reverse=True)
    assert [p["pick"] for p in picked] == list(range(1, len(picked) + 1))
    label = np.load(folder / "label.npy")
    free = np.load(folder / "free.npy")
    for p, cdir in zip(picked, res["candidates"]):
        r, c = p["row"], p["col"]
        assert p["candidate"] == f"bumps_r{r:04d}_c{c:04d}"
        assert p["free_share"] == pytest.approx(free[r:r + 80, c:c + 80].mean())
        assert p["connected_share"] >= 0.5 and p["patch_share"] <= 0.5
        if p["kind"] == "obstacles":
            assert 0.3 <= p["free_share"] <= 0.97 and p["detour_p90"] <= 2.5
        # the candidate built as its own crop is the same ground: equal labels away from its edges
        cand = np.load(f"{cdir}/label.npy")
        assert cand.shape == (80, 80)
        m = S.tile_margin(cfg)
        assert np.mean(cand[m:-m, m:-m] != label[r + m:r + 80 - m, c + m:c + 80 - m]) < 2e-3
        assert (root / "data" / "candidates" / p["candidate"] / "bumps" / "view3d.html").is_file()
    assert any("candidate 1" in ln for ln in lines)


def test_second_run_reuses_the_labels(scanned):
    root, cfg, _, _ = scanned
    lines = []
    res = S.run_scan("bumps", cfg, candidates=False, log=lines.append)
    assert "[scan] labels up to date" in lines and res["candidates"] == []
    assert any(" 0 measured, " in ln for ln in lines)          # the window measures are reused too
    other = _cfg(root / "sites", root / "data", top_k=1, max_patch_share=0.4)   # limits and counts only
    lines = []
    assert len(S.run_scan("bumps", other, candidates=False, log=lines.append)["picked"]) <= 1
    assert "[scan] labels up to date" in lines and any(" 0 measured, " in ln for ln in lines)
    redo = _cfg(root / "sites", root / "data", n_pairs=40)    # a measured setting: measured again
    lines = []
    S.run_scan("bumps", redo, candidates=False, log=lines.append)
    assert "[scan] labels up to date" in lines and any(" 0 reused, " in ln for ln in lines)


def test_gallery_lists_every_candidate(scanned):
    from terrainpath.gallery import THUMB_NAME, write_gallery

    root, cfg, res, _ = scanned
    data = root / "data"
    S.run_scan("bumps", cfg, candidates=False, log=lambda *_: None)   # scan.json as the fixture left it
    (data / "places.json").write_text(json.dumps({"bumps": {"kind": "Test mounds"}}), encoding="utf-8")
    page = write_gallery(data)
    text = page.read_text(encoding="utf-8")
    assert page == data / "index.html" and "Test mounds" in text and "scan/bumps/scan_overview.png" in text
    assert "http://" not in text and "https://" not in text and "<script" not in text
    for p, cdir in zip(res["picked"], res["candidates"]):
        assert f"candidates/{p['candidate']}/bumps/view3d.html" in text
        with Image.open(f"{cdir}/{THUMB_NAME}") as im:
            assert im.size == (320, 320)
