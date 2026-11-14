import json

import numpy as np
import pytest

from terrainpath import belief as bl
from terrainpath.config import BeliefCfg, Config


def mk(**kw):
    base = dict(patch_cells=10, n_resamples=500)
    base.update(kw)
    return Config(belief=BeliefCfg(**base))  # cell_size_m 0.2 -> patch side 2 m


def rng():
    return np.random.default_rng(1)


def test_alpha_zero_equals_mean():
    d = rng().random(400)
    assert bl.upper_cvar(d, 0) == d.mean()
    cfg = mk(alpha=0.0, n_resamples=4000)
    scores = [0.1, 0.4, 0.9, 0.7]
    mean, cost, _, _ = bl.patch_risk(scores, cfg, rng())
    assert mean == pytest.approx((sum(scores) + 0.5) / 5)
    assert cost == pytest.approx(mean, abs=0.02)


def test_alpha_monotone():
    d = rng().random(300)
    vals = [bl.upper_cvar(d, a) for a in (0, 0.05, 0.1, 0.3, 0.5, 0.9, 0.99, 1.0)]
    assert all(b >= a for a, b in zip(vals, vals[1:]))
    s = [0.2, 0.8, 0.5]
    assert bl.patch_risk(s, mk(alpha=0.6), rng())[1] >= bl.patch_risk(s, mk(alpha=0.1), rng())[1]


def test_identical_scores_zero_spread():
    cfg = mk(prior_score=0.8, prior_weight=1)
    assert bl.patch_risk([0.8] * 5, cfg, rng())[2] == 0.0
    d = bl.bayesian_bootstrap_means([0.3] * 6, 100, rng())
    assert d.std() == 0.0
    assert bl.patch_risk([0.8] * 5, mk(prior_score=0.5), rng())[2] > 0


def test_unscored_costs_prior():
    cfg = mk(prior_score=0.37)
    assert bl.patch_risk([], cfg, rng()) == (0.37, 0.37, 0.0, 0)
    cost, unc, cnt = bl.belief_to_grids({}, (20, 20), cfg, "s")
    assert np.all(cost == np.float32(0.37)) and not unc.any() and not cnt.any()


def test_many_scores_outweigh_prior():
    cfg = mk(prior_score=0.1, prior_weight=1, n_resamples=2000)
    assert bl.patch_risk([0.9] * 200, cfg, rng())[1] == pytest.approx(0.9, abs=0.02)


def test_conflicting_costs_more():
    cfg = mk(alpha=0.2, n_resamples=2000)
    k = 10
    assert bl.patch_risk([0.1, 0.9] * k, cfg, rng())[1] > bl.patch_risk([0.5] * 2 * k, cfg, rng())[1]


def rec(pr, pc, score, rnd=0, **kw):
    return {"patch": [pr, pc], "score": score, "round": rnd, **kw}


def test_load_up_to_round(tmp_path):
    p = tmp_path / "d" / "belief.jsonl"
    bl.append_scores(p, [rec(0, 0, 0.1, 0), rec(0, 1, 0.2, 1)], (20, 20), 10)
    bl.append_scores(p, [rec(0, 0, 0.3, 2)], (20, 20), 10)
    assert bl.load_belief(p) == {(0, 0): [0.1, 0.3], (0, 1): [0.2]}
    assert bl.load_belief(p, last_round=1) == {(0, 0): [0.1], (0, 1): [0.2]}
    assert bl.load_belief(tmp_path / "none.jsonl") == {}


def test_append_only_and_rejects(tmp_path):
    p = tmp_path / "belief.jsonl"
    bl.append_scores(p, [rec(0, 0, 0.1)], (20, 20), 10)
    before = p.read_bytes()
    bl.append_scores(p, [rec(1, 1, 0.9, 1, provenance={"m": "x"})], (20, 20), 10)
    after = p.read_bytes()
    assert after.startswith(before) and after.endswith(b"\n") and len(after) > len(before)
    for bad in (rec(2, 0, 0.5), rec(0, -1, 0.5), rec(0, 0, 1.5), rec(0, 0, -0.1),
                rec(0, 0, float("nan")), rec(0, 0, 0.5, -1), rec(0, 0, 0.5, provenance=3),
                rec(0.5, 0, 0.5)):
        with pytest.raises(ValueError):
            bl.append_scores(p, [rec(0, 0, 0.2), bad], (20, 20), 10)
        assert p.read_bytes() == after


def test_partial_edge_patches():
    assert bl.patch_grid_shape((25, 31), 10) == (3, 4)
    assert bl.cell_to_patch(24, 30, 10) == (2, 3)
    assert bl.patch_cells(2, 3, 10, (25, 31)) == (20, 25, 30, 31)
    assert bl.patch_cells(0, 0, 10, (25, 31)) == (0, 10, 0, 10)


def test_belief_to_grids_paints_cells():
    cfg = mk(prior_score=0.5)
    cost, unc, cnt = bl.belief_to_grids({(2, 3): [0.9] * 5}, (25, 31), cfg, "s")
    assert cost.dtype == np.float32 and unc.dtype == np.float32 and cnt.dtype == np.int32
    assert (cnt[20:25, 30:31] == 5).all() and cnt.sum() == 5 * 5 * 1
    assert (cost[20:25, 30:31] > 0.5).all()
    assert (cost[:20] == 0.5).all()


def test_determinism_and_isolation():
    cfg = mk()
    a = bl.belief_to_grids({(0, 0): [0.1, 0.9], (1, 1): [0.4, 0.6, 0.2]}, (20, 20), cfg, "s")
    b = bl.belief_to_grids({(1, 1): [0.4, 0.6, 0.2], (0, 0): [0.1, 0.9]}, (20, 20), cfg, "s")
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    c = bl.belief_to_grids({(0, 0): [0.1, 0.9, 0.5], (1, 1): [0.4, 0.6, 0.2]}, (20, 20), cfg, "s")
    assert np.array_equal(a[0][10:, 10:], c[0][10:, 10:])
    assert not np.array_equal(a[0][:10, :10], c[0][:10, :10])


def test_soft_edge_blurs():
    belief = {(0, 0): [0.0] * 30}
    hard, _, _ = bl.belief_to_grids(belief, (20, 20), mk(prior_score=1.0), "s")
    soft, _, _ = bl.belief_to_grids(belief, (20, 20), mk(prior_score=1.0, soft_edge_cells=2.0), "s")
    assert hard[5, 9] < 0.1 and hard[5, 10] == 1.0
    assert soft[5, 10] < 1.0 and soft[5, 9] > hard[5, 9]
    assert soft.min() >= 0 and soft.max() <= 1


def test_paths_hand_worked():
    cfg = mk()  # patch side 2 m, grid 40x40 cells -> 4x4 patches
    g = (40, 40)
    horiz = np.array([[0.5, 3.0], [7.5, 3.0]])  # y=3 -> patch row 1
    assert bl.patches_on_paths([horiz], g, cfg) == {(1, c): 1 for c in range(4)}
    diag = np.array([[0.5, 0.5], [3.5, 3.5]])  # passes through corner (2, 2)
    assert bl.patches_on_paths([diag], g, cfg) == {(0, 0): 1, (1, 1): 1}
    short = np.array([[2.2, 2.2], [3.0, 3.5]])
    assert bl.patches_on_paths([short], g, cfg) == {(1, 1): 1}
    two = bl.patches_on_paths([short, np.array([[2.5, 0.5], [2.5, 7.9]])], g, cfg)
    assert two[(1, 1)] == 2 and two[(0, 1)] == 1 and two[(3, 1)] == 1


def test_paths_boundary_and_outside():
    cfg = mk()
    g = (40, 40)
    along = np.array([[0.5, 2.0], [3.0, 2.0]])  # along row boundary y=2 -> row 1
    assert bl.patches_on_paths([along], g, cfg) == {(1, 0): 1, (1, 1): 1}
    out = np.array([[-5.0, 1.0], [1.0, 1.0], [1.0, -5.0]])
    assert bl.patches_on_paths([out], g, cfg) == {(0, 0): 1}
    assert bl.patches_on_paths([np.array([[50.0, 50.0], [60.0, 60.0]])], g, cfg) == {}
    zigzag = np.array([[0.5, 0.5], [1.5, 0.5], [0.5, 1.0]])
    assert bl.patches_on_paths([zigzag], g, cfg) == {(0, 0): 1}


def test_summary():
    s = bl.belief_summary({(0, 0): [0.2, 0.4], (1, 0): [0.5]}, (20, 30), 10)
    assert s["n_patches_scored"] == 2 and s["n_scores"] == 3
    assert s["scores_per_patch"] == {"mean": 1.5, "min": 1, "max": 2}
    assert s["mean_spread"] == pytest.approx(0.05)
    assert s["n_patches_total"] == 6 and s["share_scored"] == pytest.approx(1 / 3)
    json.dumps(s)
    assert bl.belief_summary({})["n_scores"] == 0
