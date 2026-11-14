"""Loop-level properties: what must hold across belief -> semantics -> fusion -> planner
for the refinement loop in progress.md to make sense.

The per-module tests check each part against implementation.md. These check the parts
together, against the research idea. Nothing here calls a VLM or a diffusion model:

- a scripted function plays the VLM (a hidden "true danger" per patch, plus noise);
- the planner plays the model (its own route is the "proposed path" each round).

Grid: 64 x 64 cells of 0.2 m, patches of 8 cells, so an 8 x 8 patch grid. Flat ground
unless a test says otherwise, so only the belief moves the routes.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from terrainpath.align import SiteGrid
from terrainpath.belief import append_scores, belief_to_grids, load_belief, patches_on_paths
from terrainpath.expert import cells_to_metres, min_cost_paths_from, weighted_astar
from terrainpath.fusion import expert_cost_map, fuse_cost, obstacle_map, preset_weights
from terrainpath.geometry import inflate_mask
from terrainpath.semantics import BeliefSemantics

N = 64          # grid side, cells
P = 8           # patch side, cells
SHAPE = (N, N)
SITE = "loop"
START, GOAL = (2, 20), (61, 20)   # both in patch column 2
FLAT = np.zeros(SHAPE, np.float32)
OPEN = np.zeros(SHAPE, bool)


# ---------------------------------------------------------------- helpers

@pytest.fixture
def cfg(make_config):
    return make_config({"belief": {"patch_cells": P}})


def _sem(belief, cfg):
    return belief_to_grids(belief, SHAPE, cfg, SITE)[0]


def _cost(cfg, sem, blocked=OPEN, preset="balanced", geom=FLAT):
    w_g, w_s = preset_weights(cfg, preset)
    return expert_cost_map(fuse_cost(geom, sem, w_g, w_s), blocked)


def _plan(cfg, sem, blocked=OPEN, preset="balanced", start=START, goal=GOAL):
    res = weighted_astar(_cost(cfg, sem, blocked, preset), start, goal, cfg.grid.cell_size_m)
    assert res is not None, "no route"
    return res[0]


def _patches(cells):
    return {(int(r) // P, int(c) // P) for r, c in cells}


def _share_in(cells, patches):
    return float(np.mean([(int(r) // P, int(c) // P) in patches for r, c in cells]))


def _edge_cost(cells, cost, cell):
    """Cost of a cell path under the planners' own edge rule."""
    c = cost[cells[:, 0], cells[:, 1]].astype(np.float64)
    d = np.hypot(*np.diff(cells, axis=0).T) * cell
    return float((d * 0.5 * (c[:-1] + c[1:])).sum())


def _scored(patches, score, k=4):
    return {p: [score] * k for p in patches}


# ---------------------------------------------------------------- the loop moves routes

def test_empty_belief_gives_the_plain_shortest_route(cfg):
    """Round 0 with no scores: every patch costs the prior, so semantics cannot bend a route."""
    cells = _plan(cfg, _sem({}, cfg))
    assert set(cells[:, 1].tolist()) == {START[1]}
    assert (cells == _plan(cfg, FLAT, preset="shortest")).all()


def test_bad_scores_on_the_route_move_the_next_route(cfg):
    """Propose -> Look -> Update -> Improve: ground the route crossed is scored dangerous,
    and the next route leaves that ground although it is longer."""
    r0 = _plan(cfg, _sem({}, cfg))
    crossed = patches_on_paths([cells_to_metres(r0, cfg.grid.cell_size_m)], SHAPE, cfg)
    bad = {p for p in crossed if 2 <= p[0] <= 5}          # leave start and goal patches alone
    assert len(bad) == 4
    r1 = _plan(cfg, _sem(_scored(bad, 0.95), cfg))
    assert _share_in(r0, bad) > 0.5
    assert _share_in(r1, bad) == 0.0
    assert len(r1) >= len(r0)


def test_good_scores_off_the_route_attract_it(cfg):
    """A strip scored safe (a trail) next to the straight line pulls the route onto it."""
    trail = {(pr, 3) for pr in range(1, 7)}
    r0 = _plan(cfg, _sem({}, cfg))
    r1 = _plan(cfg, _sem(_scored(trail, 0.05), cfg))
    assert _share_in(r0, trail) == 0.0
    assert _share_in(r1, trail) > 0.6


def test_no_new_scores_means_no_change(cfg, tmp_path):
    """A round that adds no scores reproduces the previous cost map and routes exactly,
    so any change between rounds comes from new VLM scores and nothing else."""
    path = tmp_path / "belief.jsonl"
    recs = [{"patch": [pr, 2], "score": s, "round": 1} for pr in (2, 3, 4) for s in (0.7, 0.9, 0.8)]
    append_scores(path, recs, SHAPE, P)
    grid = SiteGrid(SITE, FLAT, np.zeros(SHAPE + (3,), np.uint8), ~OPEN, cfg.grid.cell_size_m)
    prov = BeliefSemantics(path, cfg)
    s0, s1, s2 = (prov.compute(grid, n)[0] for n in (0, 1, 2))
    assert (s0 == cfg.belief.prior_score).all()
    assert not (s1 == s0).all()
    assert s1.tobytes() == s2.tobytes()
    assert (_plan(cfg, s1) == _plan(cfg, s2)).all()
    assert load_belief(path, last_round=0) == {}


# ---------------------------------------------------------------- limits of what scores can do

def _wall_with_gap():
    blocked = np.zeros(SHAPE, bool)
    blocked[30:34, :] = True
    blocked[30:34, 28:41] = False
    return blocked


def test_scores_never_open_blocked_ground_or_close_free_ground(cfg):
    """The kart's limits come from geometry only. A patch scored perfectly safe stays blocked;
    a patch scored as dangerous as possible stays passable, only expensive."""
    blocked = _wall_with_gap()
    wall = {(pr, pc) for pr in (3, 4) for pc in range(8)}
    gap = {(3, 4), (4, 4)}
    belief = _scored(wall - gap, 0.0)
    belief.update(_scored(gap, 1.0))
    w_g, w_s = preset_weights(cfg, "cautious")
    cost = _cost(cfg, _sem(belief, cfg), blocked, "cautious")
    assert np.isinf(cost[blocked]).all()
    assert np.isfinite(cost[~blocked]).all() and cost[~blocked].max() <= 1.0 + w_s + 1e-6
    cells = _plan(cfg, _sem(belief, cfg), blocked, "cautious")
    assert not blocked[cells[:, 0], cells[:, 1]].any()
    crossing = cells[(cells[:, 0] >= 30) & (cells[:, 0] < 34)]
    assert ((crossing[:, 1] >= 28) & (crossing[:, 1] < 41)).all()


def test_shortest_baseline_ignores_the_belief(cfg):
    """The shortest-path baseline must not be touched by VLM scores, or it is no baseline."""
    belief = _scored({(pr, 2) for pr in range(8)}, 0.95)
    a = _cost(cfg, _sem({}, cfg), preset="shortest")
    b = _cost(cfg, _sem(belief, cfg), preset="shortest")
    assert (a == 1.0).all() and (b == 1.0).all()
    assert (_plan(cfg, _sem(belief, cfg), preset="shortest")[:, 1] == START[1]).all()


def test_expert_keeps_clearance_the_model_input_does_not_show(cfg):
    """Routes are planned on the inflated mask, so they stay more than the inflation radius
    from blocked cells, while the model's obstacle map is the un-inflated one."""
    cell, radius = cfg.grid.cell_size_m, cfg.kart.inflate_radius_m
    blocked = _wall_with_gap()
    inflated = inflate_mask(blocked, radius, cell)
    assert (obstacle_map(blocked) == blocked).all() and inflated.sum() > blocked.sum()
    cells = _plan(cfg, _sem({}, cfg), inflated)
    dist = ndimage.distance_transform_edt(~blocked) * cell
    assert dist[cells[:, 0], cells[:, 1]].min() > radius


# ---------------------------------------------------------------- the two open knobs

@pytest.mark.parametrize("prior,stays", [(0.5, True), (0.05, False)])
def test_prior_decides_caution_or_exploration(make_config, prior, stays):
    """Hard question 3. The route's own corridor has been scored 0.3. If unscored ground is
    assumed worse (prior 0.5) the route stays on known ground; if it is assumed better
    (prior 0.05) the route leaves for ground nobody has looked at."""
    cfg = make_config({"belief": {"patch_cells": P, "prior_score": prior}})
    known = {(pr, 2) for pr in range(8)}
    cells = _plan(cfg, _sem(_scored(known, 0.3), cfg))
    share = _share_in(cells, known)
    assert share > 0.95 if stays else share < 0.5


def _two_corridors():
    """A blocked block in the middle; the left and right ways round are the same length."""
    blocked = np.zeros(SHAPE, bool)
    blocked[16:48, 16:48] = True
    return blocked, (4, 31), (59, 31)


def test_disagreement_is_charged_only_when_risk_averse(make_config):
    """Left corridor: the VLM always says 0.5. Right corridor: it says 0.1 half the time and
    0.9 the other half. Same mean. With alpha 0 they cost the same; with a high alpha the
    corridor the VLM cannot agree on costs more, and the route takes the other one."""
    blocked, start, goal = _two_corridors()
    left = {(pr, pc) for pr in range(8) for pc in (0, 1)}
    right = {(pr, pc) for pr in range(8) for pc in (6, 7)}
    belief = {p: [0.5] * 8 for p in left}
    belief.update({p: [0.1, 0.9] * 4 for p in right})

    neutral = make_config({"belief": {"patch_cells": P, "alpha": 0.0, "n_resamples": 2000}})
    sem = _sem(belief, neutral)
    assert abs(float(sem[:, :16].mean()) - float(sem[:, 48:].mean())) < 0.02

    averse = make_config({"belief": {"patch_cells": P, "alpha": 0.9, "n_resamples": 2000}})
    sem = _sem(belief, averse)
    assert float(sem[:, 48:].mean()) > float(sem[:, :16].mean()) + 0.1
    cells = _plan(averse, sem, blocked, start=start, goal=goal)
    assert cells[:, 1].max() < 48 and cells[:, 1].min() < 16


# ---------------------------------------------------------------- the loop as a whole

def _true_danger():
    """Hidden truth per patch: ordinary ground 0.3, a swamp band 0.9 across the tile,
    one safe crossing (0.1) two patches east of the straight line."""
    t = np.full((N // P, N // P), 0.3)
    t[3:5, :] = 0.9
    t[3:5, 4] = 0.1
    return t


def _run_loop(cfg, truth, rounds, k, noise, seed):
    """Plan, score the patches the route crossed (k noisy looks each), update, repeat."""
    rng = np.random.default_rng(seed)
    cell = cfg.grid.cell_size_m
    true_cost = _cost(cfg, np.kron(truth, np.ones((P, P))).astype(np.float32))
    belief: dict = {}
    history = []
    for _ in range(rounds):
        cells = _plan(cfg, _sem(belief, cfg))
        history.append(_edge_cost(cells, true_cost, cell))
        for p in sorted(patches_on_paths([cells_to_metres(cells, cell)], SHAPE, cfg)):
            looks = np.clip(truth[p] + rng.normal(0.0, noise, k), 0.0, 1.0)
            belief.setdefault(p, []).extend(looks.tolist())
    oracle = min_cost_paths_from(true_cost, START, [GOAL], cell)[0][1]
    return history, oracle, belief


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_loop_finds_the_good_route_without_scoring_everything(make_config, seed):
    """The whole idea in miniature. Scoring only the ground its own routes cross, with a
    noisy scorer, the loop ends close to the best route on the hidden truth, and gets there
    having looked at well under the whole tile.

    It needs unscored ground to look no worse than ordinary scored ground (prior 0.3 here,
    the true danger of ordinary ground). See the next test for what the 0.5 default does.
    This checks the plumbing with a made-up scorer; it is not evidence about a real VLM.
    """
    cfg = make_config({"belief": {"patch_cells": P, "prior_score": 0.3}})
    truth = _true_danger()
    history, oracle, belief = _run_loop(cfg, truth, rounds=10, k=4, noise=0.1, seed=seed)
    assert history[0] > 1.15 * oracle           # round 0 walks straight through the swamp
    assert history[-1] <= 1.05 * oracle         # the last round uses the crossing
    assert min(history) == pytest.approx(history[-1], rel=0.05)   # and it stayed there
    assert (3, 4) in belief or (4, 4) in belief
    assert len(belief) <= 0.6 * truth.size      # fewer patches looked at than scoring all 64


def test_loop_with_cautious_prior_ends_no_worse_than_it_started(cfg):
    """With the default prior (0.5, worse than ordinary ground at 0.3) the same loop tries the
    two neighbouring swamp columns, finds them bad, and returns to its first route for good:
    it never reaches the crossing two patches away, because every step off known ground looks
    expensive. Measured when this was written: 13 of 64 patches scored, true cost back at the
    round-0 value from round 3 on. That is hard question 3 in progress.md. Only the safe half
    is asserted here (the loop does not end worse than round 0), so adding a way to explore
    will not break this test.
    """
    history, oracle, _ = _run_loop(cfg, _true_danger(), rounds=10, k=4, noise=0.1, seed=0)
    assert history[-1] <= history[0] * 1.001
    assert history[-1] >= oracle
