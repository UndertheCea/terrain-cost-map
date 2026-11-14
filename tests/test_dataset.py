"""Tests for terrainpath.dataset."""
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from conftest import _height_grid, _world_xml, ground_texture
from conftest import test_config as make_cfg
from terrainpath.dataset import (
    apply_symmetry,
    build_index,
    check_dataset,
    iter_samples,
    load_sample,
    normalise_height,
    rasterise_keepout,
    run_dataset,
)

SPLIT = {"dataset": {"split": {"train": ["wall"], "val": [], "test": []}}}


# ------------------------------------------------------------------ symmetry (pure)

def _cell_of(uv, s):
    return np.floor((np.asarray(uv, np.float64) + 1.0) / 2.0 * s).astype(int)


def _fake_sample(s=8, n=11, seed=0):
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, s, size=(n, 2))  # (col, row)
    wp = ((cells + 0.5) * 2.0 / s - 1.0).astype(np.float32)
    return {
        "height": rng.normal(size=(s, s)).astype(np.float32),
        "obstacle": rng.random((s, s)) < 0.4,
        "rgb": rng.integers(0, 255, size=(s, s, 3), dtype=np.uint8),
        "start_uv": wp[0].copy(), "goal_uv": wp[-1].copy(), "waypoints": wp,
        "site": "x", "symmetry": 0,
    }, cells


@pytest.mark.parametrize("k", range(8))
def test_symmetry_obstacle_lookup(k):
    s = 8
    sample, cells = _fake_sample(s)
    out = apply_symmetry(sample, k)
    assert out["symmetry"] == k and sample["symmetry"] == 0
    for name in ("height", "obstacle", "rgb"):
        assert out[name].shape == sample[name].shape and out[name].dtype == sample[name].dtype
    old = sample["obstacle"][cells[:, 1], cells[:, 0]]
    nc = _cell_of(out["waypoints"], s)
    assert np.array_equal(out["obstacle"][nc[:, 1], nc[:, 0]], old)
    # every map moves together, and start/goal follow the same transform
    for name in ("height", "rgb"):
        assert np.array_equal(out[name][nc[:, 1], nc[:, 0]], sample[name][cells[:, 1], cells[:, 0]])
    assert np.array_equal(out["start_uv"], out["waypoints"][0])
    assert np.array_equal(out["goal_uv"], out["waypoints"][-1])
    assert out["waypoints"].dtype == np.float32


def test_symmetry_group_structure():
    sample, _ = _fake_sample()

    def same(a, b):
        return all(np.array_equal(a[n], b[n]) for n in ("height", "obstacle", "rgb", "start_uv",
                                                         "goal_uv", "waypoints"))

    cur = sample
    for _ in range(4):
        cur = apply_symmetry(cur, 1)
    assert same(cur, sample)
    # every element has an inverse inside the group
    for k in range(8):
        k_img = apply_symmetry(sample, k)
        assert any(same(apply_symmetry(k_img, j), sample) for j in range(8))
    # the eight images are distinct for an asymmetric sample
    imgs = [apply_symmetry(sample, k)["height"] for k in range(8)]
    assert len({a.tobytes() for a in imgs}) == 8
    with pytest.raises(ValueError):
        apply_symmetry(sample, 8)


def test_normalise_and_keepout_raster():
    cfg = make_cfg({"dataset": {"height_norm_m": 2.0}})
    t = np.random.default_rng(1).normal(5.0, 3.0, size=(16, 16))
    n = normalise_height(t, cfg)
    assert n.dtype == np.float32 and abs(float(n.mean())) < 1e-6
    assert np.allclose(n, (t - t.mean()) / 2.0, atol=1e-5)
    m = rasterise_keepout([[1, 2, 3, 5]], (8, 8))
    assert m.dtype == bool and m.sum() == 6 and m[1:3, 2:5].all()


# ------------------------------------------------------------- pipeline (module scope)

@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    from terrainpath.align import run_align
    from terrainpath.expert import run_expert, run_queries
    from terrainpath.geometry import run_geometry
    from terrainpath.semantics import run_semantics

    root = tmp_path_factory.mktemp("ds")
    folder = root / "sites" / "wall"
    (folder / "mesh").mkdir(parents=True)

    def fn(X, Y):
        return np.where((X >= 38) & (X <= 42) & ~((Y >= 34) & (Y <= 46)), 1.0, 0.0)

    (folder / "wall.world").write_text(_world_xml(80.0, 80.0, 8.0), encoding="utf-8")
    vals = np.round(np.clip(_height_grid(129, 80.0, 80.0, fn), 0, 1) * 65535).astype(np.uint16)
    Image.fromarray(vals).save(folder / "mesh" / "height_map.png")
    Image.fromarray(ground_texture(160, 4), "RGB").save(folder / "mesh" / "aerial.png")
    data = root / "data"
    cfg = make_cfg({**SPLIT, "semantics": {"provider": "zero"},
                       "expert": {"queries_per_tile": 3, "keepout": {"query_share": 0.7}}},
                      data_dir=data)
    sdir = data / "wall"
    sg, tiles = run_align(folder, sdir, cfg)
    run_geometry(sdir, cfg)
    queries = run_queries(sdir, sg, tiles, cfg)
    run_semantics(sdir, sg, 0, cfg)
    run_expert(sdir, sg, tiles, queries, 0, cfg)
    index = build_index(SPLIT_SITES, 0, cfg)
    return SimpleNamespace(root=root, data=data, cfg=cfg, index=index, queries=queries)


SPLIT_SITES = {"train": ["wall"], "val": [], "test": []}


def _routes(data):
    p = data / "wall" / "round_0" / "routes.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()]


def _write_routes(data, routes):
    p = data / "wall" / "round_0" / "routes.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in routes))


def _copy_env(pipe, tmp_path, name="c"):
    data = tmp_path / name
    shutil.copytree(pipe.data, data)
    return data, make_cfg({**SPLIT, "semantics": {"provider": "zero"},
                                            "expert": {"queries_per_tile": 3,
                                                       "keepout": {"query_share": 0.7}}},
                             data_dir=data)


def test_index_records(pipe):
    idx = pipe.index
    assert idx and all(r["split"] == "train" and r["site"] == "wall" and r["round"] == 0 for r in idx)
    assert any(r["is_shortest"] for r in idx) and any(not r["is_shortest"] for r in idx)
    for r in idx:
        assert r["train"] == (not r["is_shortest"])
        assert len(r["waypoints_uv"]) == pipe.cfg.dataset.n_waypoints
        assert set(r) >= {"split", "site", "round", "tile_id", "row0", "col0", "size", "query_id",
                          "route_id", "presets", "is_shortest", "train", "start_uv", "goal_uv",
                          "waypoints_uv", "keepout"}
    json.dumps(idx)
    assert [r["route_id"] for r in idx] == [r["route_id"] for r in _routes(pipe.data)]
    with pytest.raises(FileNotFoundError):
        build_index({"train": ["nope"]}, 0, pipe.cfg)
    with pytest.raises(FileNotFoundError):
        build_index(SPLIT_SITES, 7, pipe.cfg)


def test_load_sample_and_keepout(pipe):
    cfg = pipe.cfg
    cache = {}
    withko = [r for r in pipe.index if r["keepout"]]
    assert withko, "fixture should produce keep-out queries"
    blocked = np.load(pipe.data / "wall" / "blocked.npy")
    assert blocked.any()
    for rec in withko[:5] + pipe.index[:5]:
        s, r0, c0 = rec["size"], rec["row0"], rec["col0"]
        smp = load_sample(rec, cfg, site_cache=cache)
        ko = rasterise_keepout(rec["keepout"], (s, s))
        want = blocked[r0:r0 + s, c0:c0 + s] | ko
        assert smp["obstacle"].dtype == bool and np.array_equal(smp["obstacle"], want)
        assert ko[ko].size == 0 or smp["obstacle"][ko].all()
        assert smp["height"].shape == (s, s) and smp["height"].dtype == np.float32
        assert abs(float(smp["height"].mean())) < 1e-5
        assert smp["rgb"].shape == (s, s, 3) and smp["rgb"].dtype == np.uint8
        assert smp["start_uv"].shape == (2,) and smp["start_uv"].dtype == np.float32
        assert smp["waypoints"].shape == (cfg.dataset.n_waypoints, 2)
        assert "cost" not in smp and "sem_cost" not in smp
        assert np.allclose(smp["waypoints"][0], smp["start_uv"], atol=1e-5)
        assert np.allclose(smp["waypoints"][-1], smp["goal_uv"], atol=1e-5)
        assert (smp["site"], smp["route_id"], smp["train"]) == ("wall", rec["route_id"], rec["train"])
        no = load_sample(rec, cfg, with_rgb=False, site_cache=cache)
        assert "rgb" not in no
        sym = load_sample(rec, cfg, symmetry=5, site_cache=cache)
        assert sym["symmetry"] == 5
        assert np.array_equal(sym["obstacle"], apply_symmetry(smp, 5)["obstacle"])
    assert list(cache) == ["wall"]


def test_check_passes_and_run_dataset(pipe, tmp_path):
    rep = check_dataset(pipe.index, pipe.cfg)
    assert rep["ok"], rep["failures"][:3]
    n_train = sum(r["train"] for r in pipe.index)
    assert rep["n_train"] == n_train and rep["n_baseline"] == len(pipe.index) - n_train > 0
    assert rep["samples_per_split"] == {"train": len(pipe.index)}
    assert rep["routes_per_preset"]["shortest"] > 0

    data, cfg = _copy_env(pipe, tmp_path)
    r1 = run_dataset(0, cfg)
    out = data / "dataset" / "round_0"
    ip, rp = out / "index.jsonl", out / "report.json"
    assert ip.is_file() and rp.is_file() and r1["ok"]
    rep_json = json.loads(rp.read_text())
    assert rep_json["routes_sha256"]["wall"] and rep_json["config_hash"]
    assert str(tmp_path) not in rp.read_text()
    assert [json.loads(line) for line in ip.read_text().splitlines()] == build_index(SPLIT_SITES, 0, cfg)
    m1 = (ip.stat().st_mtime_ns, rp.stat().st_mtime_ns)
    run_dataset(0, cfg)
    assert (ip.stat().st_mtime_ns, rp.stat().st_mtime_ns) == m1
    run_dataset(0, cfg, force=True)
    assert ip.read_bytes() == ip.read_bytes() and rp.read_text() == json.dumps(
        json.loads(rp.read_text()), sort_keys=True, indent=2) + "\n"

    # iter_samples: baselines skipped by default, deterministic augmentation
    train = list(iter_samples(0, "train", cfg))
    assert len(train) == n_train and all(s["train"] for s in train) and all(s["symmetry"] == 0 for s in train)
    allr = list(iter_samples(0, "train", cfg, include_baselines=True))
    assert len(allr) == len(pipe.index) and any(not s["train"] for s in allr)
    assert list(iter_samples(0, "val", cfg)) == []
    assert "rgb" not in next(iter_samples(0, "train", cfg, with_rgb=False))
    a1 = list(iter_samples(0, "train", cfg, augment=True, epoch=0))
    a2 = list(iter_samples(0, "train", cfg, augment=True, epoch=0))
    a3 = list(iter_samples(0, "train", cfg, augment=True, epoch=1))
    assert [s["symmetry"] for s in a1] == [s["symmetry"] for s in a2]
    assert all(np.array_equal(x["obstacle"], y["obstacle"]) and np.array_equal(x["waypoints"], y["waypoints"])
               for x, y in zip(a1, a2))
    assert [s["symmetry"] for s in a1] != [s["symmetry"] for s in a3]
    assert len({s["symmetry"] for s in a1}) > 1


# ---------------------------------------------------------------- fault injection

def _failed(rep, check):
    assert not rep["ok"]
    assert any(f["check"] == check for f in rep["failures"]), rep["failures"][:3]


def _first_train(idx):
    return next(i for i, r in enumerate(idx) if r["train"])


def test_fault_route_in_blocked_cell(pipe, tmp_path):
    data, cfg = _copy_env(pipe, tmp_path)
    infl = np.load(data / "wall" / "blocked_inflated.npy")
    routes = _routes(data)
    cell = cfg.grid.cell_size_m
    hit = None
    for r in pipe.index:
        if not r["train"]:
            continue
        s = r["size"]
        win = infl[r["row0"]:r["row0"] + s, r["col0"]:r["col0"] + s]
        if win.any():
            hit = (r, np.argwhere(win)[0])
            break
    assert hit, "fixture tiles must contain inflated-blocked cells"
    rec, (br, bc) = hit
    route = next(x for x in routes if x["route_id"] == rec["route_id"])
    p = route["polyline_xy"]
    p.insert(len(p) // 2, [round((rec["col0"] + bc + 0.5) * cell, 4), round((rec["row0"] + br + 0.5) * cell, 4)])
    _write_routes(data, routes)
    _failed(check_dataset(pipe.index, cfg), "route_crosses_blocked")


def test_fault_keepout_crossing(pipe, tmp_path):
    data, cfg = _copy_env(pipe, tmp_path)
    rec = next(r for r in pipe.index if r["train"] and r["keepout"])
    routes = _routes(data)
    r0, c0, r1, c1 = rec["keepout"][0]
    cell = cfg.grid.cell_size_m
    route = next(x for x in routes if x["route_id"] == rec["route_id"])
    p = route["polyline_xy"]
    p.insert(len(p) // 2, [round((rec["col0"] + (c0 + c1) / 2) * cell, 4),
                           round((rec["row0"] + (r0 + r1) / 2) * cell, 4)])
    _write_routes(data, routes)
    _failed(check_dataset(pipe.index, cfg), "route_crosses_blocked")


def test_fault_moved_end(pipe, tmp_path):
    data, cfg = _copy_env(pipe, tmp_path)
    routes = _routes(data)
    routes[_first_train(pipe.index)]["polyline_xy"][-1][0] += 0.01
    _write_routes(data, routes)
    _failed(check_dataset(pipe.index, cfg), "ends_mismatch")
    # a rounding-sized deviation is tolerated
    routes[_first_train(pipe.index)]["polyline_xy"][-1][0] -= 0.01 - 5e-5
    _write_routes(data, routes)
    assert check_dataset(pipe.index, cfg)["ok"]
    # waypoint end off its goal
    idx = json.loads(json.dumps(pipe.index))
    idx[0]["waypoints_uv"][-1][0] -= 1e-3
    _failed(check_dataset(idx, cfg), "ends_mismatch")


def test_fault_smooth_cost(pipe, tmp_path):
    data, cfg = _copy_env(pipe, tmp_path)
    routes = _routes(data)
    r = routes[0]
    r["smooth_cost"] = r["raw_cost"] * (1 + cfg.expert.smooth.cost_margin) * 1.01
    _write_routes(data, routes)
    _failed(check_dataset(pipe.index, cfg), "smooth_cost_over_margin")


def test_fault_waypoint_outside(pipe):
    idx = json.loads(json.dumps(pipe.index))
    idx[3]["waypoints_uv"][5][1] = 1.5
    _failed(check_dataset(idx, pipe.cfg), "waypoint_outside_tile")


def test_fault_site_in_two_splits(pipe):
    idx = json.loads(json.dumps(pipe.index))
    idx[-1]["split"] = "val"
    _failed(check_dataset(idx, pipe.cfg), "site_in_multiple_splits")


def test_run_dataset_raises_on_fault(pipe, tmp_path):
    data, cfg = _copy_env(pipe, tmp_path)
    routes = _routes(data)
    routes[0]["smooth_cost"] = routes[0]["raw_cost"] * 2.0
    _write_routes(data, routes)
    with pytest.raises(ValueError, match="smooth_cost_over_margin"):
        run_dataset(0, cfg)
    out = data / "dataset" / "round_0"
    rep = json.loads((out / "report.json").read_text())
    assert rep["ok"] is False and rep["failures"]
    assert (out / "index.jsonl").is_file()
    with pytest.raises(ValueError):  # a failing report is never skipped
        run_dataset(0, cfg)
