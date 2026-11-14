import numpy as np
import pytest

from terrainpath.align import run_align
from terrainpath.belief import append_scores, patch_cells
from terrainpath.semantics import (BeliefSemantics, FileSemantics, ZeroSemantics, make_provider,
                                   run_semantics)


class G:
    name = "g"
    shape = (40, 50)


def rec(patch, score, rnd):
    return {"patch": list(patch), "score": score, "round": rnd, "provenance": {}}


def files(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.glob("*"))}


def test_belief_empty_is_prior(make_config, tmp_path):
    cfg = make_config()
    c, u, prov = BeliefSemantics(tmp_path / "belief.jsonl", cfg).compute(G, 0)
    assert c.dtype == np.float32 and u.dtype == np.float32
    assert np.all(c == np.float32(cfg.belief.prior_score)) and np.all(u == 0)
    assert prov["provider"] == "belief" and prov["belief_file"] == "belief.jsonl"


def test_zero_provider():
    c, u, _ = ZeroSemantics().compute(G, 0)
    assert c.shape == G.shape and not c.any() and not u.any()


def test_file_provider_validation(tmp_path):
    p = tmp_path / "a.npy"
    np.save(p, np.zeros((3, 3), np.float32))
    with pytest.raises(ValueError, match="shape"):
        FileSemantics(p).compute(G, 0)
    for bad in (1.5, np.nan):
        a = np.zeros(G.shape, np.float32)
        a[0, 0] = bad
        np.save(p, a)
        with pytest.raises(ValueError):
            FileSemantics(p).compute(G, 0)


def test_stripe_through_align(stripe_site, make_config, tmp_path):
    cfg = make_config()
    sg, _ = run_align(stripe_site.path, tmp_path / "al", cfg)
    p = stripe_site.info["make_stripe"](sg.shape, tmp_path / "s.npy")
    c, u, prov = FileSemantics(p).compute(sg, 0)
    mid = sg.shape[0] // 2
    assert np.all(c[mid] == 0) and np.all(c[0] == 1) and np.all(c[-1] == 1)
    assert not u.any() and len(prov["content_hash"]) == 16 and prov["file"] == "s.npy"


def test_belief_changes_only_one_patch(make_config, tmp_path):
    cfg = make_config()
    b = tmp_path / "belief.jsonl"
    prior = BeliefSemantics(b, cfg).compute(G, 0)[0]
    append_scores(b, [rec((0, 1), 0.9, 0), rec((0, 1), 0.8, 0)], G.shape, cfg.belief.patch_cells)
    c, u, cnt, prov = BeliefSemantics(b, cfg).compute_with_count(G, 0)
    r0, r1, c0, c1 = patch_cells(0, 1, cfg.belief.patch_cells, G.shape)
    mask = np.zeros(G.shape, bool)
    mask[r0:r1, c0:c1] = True
    assert np.all(c[~mask] == prior[~mask]) and np.all(c[mask] != prior[mask])
    assert np.all(cnt[mask] == 2) and not cnt[~mask].any()
    assert prov["summary"]["n_scores"] == 2


def test_make_provider(make_config, tmp_path):
    assert isinstance(make_provider(make_config(), tmp_path), BeliefSemantics)
    assert isinstance(make_provider(make_config({"semantics": {"provider": "zero"}}), tmp_path),
                      ZeroSemantics)
    f = make_provider(make_config({"semantics": {"provider": "file", "file_path": "x.npy"}}), tmp_path)
    assert isinstance(f, FileSemantics)

    class C:
        class semantics:
            provider = "nope"
    with pytest.raises(ValueError):
        make_provider(C, tmp_path)


def test_run_semantics_files_skip_and_rounds(make_config, tmp_path, monkeypatch):
    cfg = make_config()
    d = tmp_path / "data"
    d.mkdir()
    ps = cfg.belief.patch_cells
    b = d / "belief.jsonl"
    append_scores(b, [rec((0, 0), 0.7, 0)], G.shape, ps)
    meta = run_semantics(d, G, 0, cfg)
    r0 = d / "round_0"
    assert sorted(p.name for p in r0.iterdir()) == [
        "sem_cost.npy", "sem_count.npy", "sem_uncertainty.npy", "semantics.meta.json"]
    assert meta["stage"] == "semantics" and "stats" in meta
    assert str(tmp_path) not in (r0 / "semantics.meta.json").read_text()
    before = files(r0)

    calls = []
    orig = BeliefSemantics.compute_with_count
    monkeypatch.setattr(BeliefSemantics, "compute_with_count",
                        lambda self, *a: calls.append(1) or orig(self, *a))
    run_semantics(d, G, 0, cfg)
    assert not calls
    # later-round records do not touch round 0
    append_scores(b, [rec((1, 1), 0.9, 1)], G.shape, ps)
    run_semantics(d, G, 0, cfg)
    assert not calls and files(r0) == before
    run_semantics(d, G, 1, cfg)
    assert len(calls) == 1 and files(r0) == before
    c1 = np.load(d / "round_1" / "sem_cost.npy")
    assert not np.array_equal(c1, np.load(r0 / "sem_cost.npy"))
    # same-round record triggers a rerun
    append_scores(b, [rec((0, 0), 0.2, 0)], G.shape, ps)
    run_semantics(d, G, 0, cfg)
    assert len(calls) == 2 and files(r0) != before
    run_semantics(d, G, 0, cfg, force=True)
    assert len(calls) == 3


def test_deterministic(make_config, tmp_path):
    cfg = make_config()
    out = []
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        append_scores(d / "belief.jsonl", [rec((0, 0), 0.7, 0), rec((0, 0), 0.4, 0)], G.shape,
                      cfg.belief.patch_cells)
        run_semantics(d, G, 0, cfg)
        out.append(files(d / "round_0"))
    assert out[0] == out[1]
