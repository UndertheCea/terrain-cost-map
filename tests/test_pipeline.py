"""Whole-pipeline tests for terrainpath.run_pipeline (implementation.md section 9, last row).

One small flat synthetic site (80 m unscaled = 100 cells, tiles 64/32 -> 4 tiles). The module-scoped
fixtures build the same run in three data folders: seed 0 twice (rounds 0 and 1) and seed 1 once.
"""
import hashlib
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from conftest import _world_xml, ground_texture
from conftest import test_config as make_cfg
from terrainpath.belief import append_scores, patch_grid_shape
from terrainpath.run_pipeline import OPT_STAGES, ROUND_STAGES, STAGES, list_sites, main, run

SITE = "flat"
PATCH = 8
EXTRA = {"dataset": {"split": {"train": [SITE], "val": [], "test": []}},
         "belief": {"patch_cells": PATCH},
         "expert": {"queries_per_tile": 4, "max_straight_share": 1.0}}


def _make_site(sites_dir, name=SITE):
    folder = sites_dir / name
    (folder / "mesh").mkdir(parents=True)
    (folder / f"{name}.world").write_text(_world_xml(80.0, 80.0, 1.0), encoding="utf-8")
    Image.fromarray(np.zeros((65, 65), np.uint16)).save(folder / "mesh" / "height_map.png")
    Image.fromarray(ground_texture(160, 1), "RGB").save(folder / "mesh" / "aerial.png")


def _cfg(sites, data, seed=0, extra=None):
    return make_cfg({"seed": seed, **EXTRA, **(extra or {})}, sites_dir=sites, data_dir=data)


def _hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# band of patch rows across the middle (patch rows 5-6 of 13); gap: the last two patch columns
BAND_ROWS = (5, 6)
GAP_COLS = (11, 12)


def _add_stripe_scores(folder):
    shape = (100, 100)
    _, pcols = patch_grid_shape(shape, PATCH)
    recs = [{"patch": [pr, pc], "score": 1.0, "round": 1}
            for pr in BAND_ROWS for pc in range(pcols) if pc not in GAP_COLS for _ in range(8)]
    append_scores(folder / "belief.jsonl", recs, shape, PATCH)


def _build(sites, data, seed, with_round1=True):
    """Round 0 (empty belief), then optionally stripe scores and round 1."""
    cfg = _cfg(sites, data, seed)
    folder = data / SITE
    lines = []
    run(SITE, cfg, 0, log=lines.append)
    snap = {"round0": {k: v for k, v in _hashes(data).items() if "round_0/" in k},
            "queries": (folder / "queries.jsonl").read_bytes()}
    if with_round1:
        _add_stripe_scores(folder)
        run(SITE, cfg, 1, log=lines.append)
    return cfg, snap, lines


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipe")
    _make_site(root / "sites")
    return root


@pytest.fixture(scope="module")
def run_a(world):
    return _build(world / "sites", world / "data_a", 0)


@pytest.fixture(scope="module")
def run_b(world):
    return _build(world / "sites", world / "data_b", 0)


@pytest.fixture(scope="module")
def run_c(world):
    return _build(world / "sites", world / "data_c", 1, with_round1=False)


# ------------------------------------------------------------- the section 9 row

def test_same_seed_gives_identical_files(world, run_a, run_b):
    ha, hb = _hashes(world / "data_a"), _hashes(world / "data_b")
    assert ha.keys() == hb.keys()
    for ext in (".png", ".npy", ".jsonl", ".json"):
        assert any(k.endswith(ext) for k in ha), ext
    assert [k for k in ha if ha[k] != hb[k]] == []


def test_different_seed_gives_different_queries(world, run_a, run_c):
    qa = (world / "data_a" / SITE / "queries.jsonl").read_bytes()
    qc = (world / "data_c" / SITE / "queries.jsonl").read_bytes()
    assert qa != qc


def test_round_one_leaves_round_zero_untouched(world, run_a):
    _, snap, _ = run_a
    now = {k: v for k, v in _hashes(world / "data_a").items() if "round_0/" in k}
    assert set(now) == set(snap["round0"]) and len(now) > 5
    assert any(k.startswith("dataset/round_0/") for k in now)
    assert now == snap["round0"]


def test_queries_identical_across_rounds(world, run_a):
    _, snap, _ = run_a
    folder = world / "data_a" / SITE
    assert (folder / "queries.jsonl").read_bytes() == snap["queries"]
    q = {r["query_id"]: r for r in _read(folder / "queries.jsonl")}
    r0, r1 = _read(folder / "round_0" / "routes.jsonl"), _read(folder / "round_1" / "routes.jsonl")
    for routes in (r0, r1):
        assert routes
        for r in routes:
            qq = q[r["query_id"]]
            assert np.allclose(r["polyline_xy"][0], qq["start_xy"], atol=1e-3)
            assert np.allclose(r["polyline_xy"][-1], qq["goal_xy"], atol=1e-3)
    assert {r["query_id"] for r in r0} == {r["query_id"] for r in r1}


def _length_in_band(routes, cell, shortest):
    """Arc length (m) inside the patch-row band of the non-baseline (or baseline) routes,
    sampled every 5 cm along each polyline."""
    y0, y1 = BAND_ROWS[0] * PATCH * cell, (BAND_ROWS[-1] + 1) * PATCH * cell
    total = 0.0
    for r in routes:
        if bool(r["is_shortest"]) != shortest:
            continue
        p = np.asarray(r["polyline_xy"], float)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        t = np.arange(0, s[-1], 0.05)
        y = np.interp(t, s, p[:, 1])
        total += float(np.sum((y >= y0) & (y < y1)) * 0.05)
    return total


def test_high_scores_move_routes_off_the_stripe(world, run_a):
    cfg, _, _ = run_a
    folder = world / "data_a" / SITE
    r0, r1 = _read(folder / "round_0" / "routes.jsonl"), _read(folder / "round_1" / "routes.jsonl")
    cell = cfg.grid.cell_size_m
    before, after = _length_in_band(r0, cell, False), _length_in_band(r1, cell, False)
    assert before > 0.0
    assert after < before
    # the baseline ignores semantics: identical routes in both rounds
    b0 = {r["query_id"]: r["polyline_xy"] for r in r0 if r["is_shortest"]}
    b1 = {r["query_id"]: r["polyline_xy"] for r in r1 if r["is_shortest"]}
    assert b0 and b0 == b1
    # round 0 never saw the round-1 scores
    meta0 = json.loads((folder / "round_0" / "semantics.meta.json").read_text())
    assert meta0["provenance"]["summary"]["n_scores"] == 0


def test_compare_json_shows_movement(world, run_a):
    folder = world / "data_a" / SITE
    assert not (folder / "round_0" / "compare.json").exists()
    doc = json.loads((folder / "round_1" / "compare.json").read_text())
    assert doc["rows"] and doc["summary"]["n_pairs"] == len(doc["rows"])
    assert doc["summary"]["mean_moved_m"] > 0.0 and doc["summary"]["share_moved"] > 0.0
    assert list(doc) == sorted(doc)


def test_previews_exist(world, run_a):
    for n in (0, 1):
        prev = world / "data_a" / SITE / f"round_{n}" / "previews"
        assert (prev / "cost_balanced.png").is_file() and (prev / "belief.png").is_file()
        assert (prev / "previews.meta.json").is_file()
        assert len(sorted(prev.glob("routes_*.png"))) == 4
        for p in prev.glob("*.png"):
            assert Image.open(p).size[0] > 10
    assert (world / "data_a" / "dataset" / "round_1" / "report.json").is_file()


# ------------------------------------------------------------- reruns, force, prerequisites

def _stage_lines(lines):
    return [ln for ln in lines if ln.startswith("[")]


def test_second_run_skips_everything_and_rewrites_nothing(world, run_a):
    cfg, _, _ = run_a
    data = world / "data_a"

    def snapshot():
        return {p.relative_to(data).as_posix(): (p.stat().st_mtime_ns, p.read_bytes())
                for p in sorted(data.rglob("*")) if p.is_file()}

    before = snapshot()
    lines = []
    res = run(SITE, cfg, 1, log=lines.append)
    assert snapshot() == before
    stage_lines = _stage_lines(lines)
    assert len(stage_lines) == len(STAGES)
    assert all("skipped (up to date)" in ln for ln in stage_lines), stage_lines
    assert all(res[s]["status"] == "skipped" for s in STAGES)


def test_force_reruns(world):
    work = world / "data_force"
    cfg = _cfg(world / "sites", work)
    run(SITE, cfg, 0, log=lambda s: None)
    lines = []
    res = run(SITE, cfg, 0, force=True, log=lines.append)
    for s in ("align", "geometry", "queries", "semantics", "expert", "previews", "dataset"):
        assert res[s]["status"] == "ran", s
    assert res["compare"]["status"] == "none"
    assert any("[compare]" in ln and "round 0" in ln for ln in lines)


def test_missing_prerequisite_is_run_and_logged(world):
    work = world / "data_prereq"
    cfg = _cfg(world / "sites", work)
    lines = []
    res = run(SITE, cfg, 0, stages=["expert"], log=lines.append)
    assert res["semantics"]["status"] == "ran" and res["expert"]["status"] == "ran"
    assert "dataset" not in res and "previews" not in res
    assert any("[semantics] running although not requested" in ln and "sem_cost.npy" in ln for ln in lines)
    assert (work / SITE / "round_0" / "routes.jsonl").is_file()
    # asking for the dataset alone rebuilds the missing routes
    shutil.rmtree(work / SITE / "round_0")
    res = run(SITE, cfg, 0, stages=["dataset"], log=lines.append)
    assert res["semantics"]["status"] == "ran" and res["expert"]["status"] == "ran"
    assert res["dataset"]["status"] == "ran"


def test_site_not_in_split_skips_dataset(world):
    cfg = _cfg(world / "sites", world / "data_nosplit",
               extra={"dataset": {"split": {"train": [], "val": [], "test": []}}})
    lines = []
    res = run(SITE, cfg, 0, stages=["dataset"], log=lines.append)
    assert res["dataset"]["status"] == "none"
    assert any("[dataset]" in ln and "no dataset.split" in ln for ln in lines)
    assert not (world / "data_nosplit" / "dataset").exists()


def test_compare_without_previous_round_writes_nothing(world):
    cfg = _cfg(world / "sites", world / "data_cmp")
    lines = []
    res = run(SITE, cfg, 2, stages=["compare"], log=lines.append)
    assert res["compare"]["status"] == "none"
    assert not (world / "data_cmp" / SITE / "round_2" / "compare.json").exists()
    assert any("round_1/routes.jsonl does not exist" in ln for ln in lines)


# ------------------------------------------------------------- CLI

def _ov(tmp_path, world, data):
    ov = tmp_path / "o.yaml"
    ov.write_text(f"paths:\n  sites_dir: '{(world / 'sites').as_posix()}'\n  data_dir: '{data.as_posix()}'\n"
                  "tiles:\n  size_cells: 64\n  stride_cells: 32\nexpert:\n  queries_per_tile: 2\n"
                  "belief:\n  n_resamples: 200\nviz:\n  preview_max_side_px: 256\n", encoding="utf-8")
    return str(ov)


def test_list_sites_and_main_without_site(world, capsys, tmp_path):
    _make_site(world / "sites", "second")
    (world / "sites" / "not_a_site").mkdir(exist_ok=True)
    (world / "sites" / "sdf_site").mkdir(exist_ok=True)
    (world / "sites" / "sdf_site" / "model.sdf").write_text("<sdf/>")
    cfg = _cfg(world / "sites", world / "data_list")
    assert list_sites(cfg) == ["flat", "sdf_site", "second"]
    assert main(["--config", _ov(tmp_path, world, tmp_path / "d")]) == 0
    out = capsys.readouterr().out
    assert "flat" in out and "second" in out and "sdf_site" in out and "not_a_site" not in out


def test_main_rejects_bogus_stage(world, tmp_path, capsys):
    ov = _ov(tmp_path, world, tmp_path / "d")
    assert main([SITE, "--config", ov, "--stages", "align,bogus"]) != 0
    assert "bogus" in capsys.readouterr().err
    assert not (tmp_path / "d").exists()


def test_main_missing_site_is_a_clear_error(world, tmp_path, capsys):
    ov = _ov(tmp_path, world, tmp_path / "d")
    assert main(["nowhere", "--config", ov]) != 0
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "nowhere" in err and "site folder not found" in err
    assert err.count("\n") == 1
    assert main(["nowhere", "--config", ov, "--verbose"]) != 0
    assert "Traceback" in capsys.readouterr().err


def test_main_runs_a_round(world, tmp_path, capsys):
    data = tmp_path / "d"
    ov = _ov(tmp_path, world, data)
    args = [SITE, "--config", ov, "--round", "0", "--stages", "semantics,expert"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "site flat" in out and "[align] ran" in out and "[expert] ran" in out
    assert (data / SITE / "round_0" / "routes.jsonl").is_file()
    assert main(args) == 0
    assert "[expert] skipped (up to date)" in capsys.readouterr().out


def test_run_rejects_bad_arguments(world):
    cfg = _cfg(world / "sites", world / "data_bad")
    with pytest.raises(ValueError, match="unknown stage"):
        run(SITE, cfg, 0, stages=["nope"])
    with pytest.raises(ValueError, match="round"):
        run(SITE, cfg, -1)
    assert set(ROUND_STAGES) < set(STAGES)


def test_terrain_and_view3d_run_only_when_named(world):
    sites, data = world / "sites", world / "data_opt"
    cfg = _cfg(sites, data)
    lines = []
    res = run(SITE, cfg, 0, stages=["view3d"], log=lines.append)
    assert set(res) == {"align", "terrain", "view3d"}            # no geometry, no queries, no round
    assert any("running although not requested: needed by view3d" in ln for ln in lines)
    folder = data / SITE
    for name in ("ground.npy", "label.npy", "obstacle.npy", "field.npy", "terrain.meta.json",
                 "view3d.html", "terrain_3d.png"):
        assert (folder / name).is_file(), name
    assert not (folder / "blocked.npy").exists() and not (folder / "queries.jsonl").exists()
    # the flat site: everything traversable, and its 0.2 m cells get the cell-size note
    assert res["terrain"]["summary"]["label_share"]["traversable"] == 1.0
    assert any(ln.startswith("[terrain] note:") for ln in lines)
    assert run(SITE, cfg, 0, stages=["terrain"], log=lines.append)["terrain"]["status"] == "skipped"
    assert not set(OPT_STAGES) & set(STAGES)                     # the default run leaves them out
