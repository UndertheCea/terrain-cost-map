import math

import numpy as np
import pytest

from terrainpath import terrain as T
from terrainpath.config import Config, TerrainCfg, config_from_dict

CELL = 0.05           # the kart map's resolution
CFG = TerrainCfg()    # the lab stack's limits: step 0.06 m, slope 0.35 rad, window 0.333 m


def tilted(rows, cols, deg, axis="x", cell=CELL):
    r, c = np.mgrid[0:rows, 0:cols]
    run = (c if axis == "x" else r) * cell
    return (math.tan(math.radians(deg)) * run).astype(np.float32)


def classify(height, valid=None, cell=CELL, cfg=CFG):
    valid = np.ones(height.shape, bool) if valid is None else valid
    return T.classify(height, valid, cell, cfg)


def inner(a, m=10):
    return a[m:-m, m:-m]


# ------------------------------------------------------------------ windows

def test_window_sizes_match_the_kart_stack():
    assert T.window_cells(0.333, 0.05) == 7
    assert len(T.window_offsets(7)) == 149        # disk of radius 7 cells
    assert len(T.window_offsets(1)) == 9 and len(T.window_offsets(0)) == 9
    assert T.window_cells(0.0, 0.05) == 0 and T.window_cells(float("nan"), 0.05) == 0


def test_step_rule_slope_depends_on_cell_size():
    # at the kart's 0.05 m cells the step rule fires above the 20 deg slope limit, at 0.2 m far below
    assert T.step_rule_slope_deg(0.06, 2, 0.05) > math.degrees(CFG.max_slope_rad)
    assert T.step_rule_slope_deg(0.06, 2, 0.2) < 10


# ------------------------------------------------------------------ ground

def test_median_removes_a_spike_and_keeps_unknown():
    h = np.zeros((30, 30), np.float32)
    h[15, 15] = 0.5
    known = np.ones_like(h, bool)
    known[3, 3] = False
    g = T.median_ground(h, known, 7)
    assert g[15, 15] == 0.0
    assert np.isnan(g[3, 3]) and np.isfinite(g).sum() == h.size - 1


def test_median_is_the_lower_middle_value():
    h = np.array([[0.0, 1.0], [2.0, 3.0]], np.float32)
    g = T.median_ground(h, np.ones_like(h, bool), 1)   # each window is all four cells
    assert np.all(g == 1.0)


def test_median_does_not_depend_on_block_rows():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(40, 23)).astype(np.float32)
    known = rng.random((40, 23)) > 0.1
    a, b = T.median_ground(h, known, 3, block_rows=7), T.median_ground(h, known, 3, block_rows=1000)
    assert np.array_equal(a, b, equal_nan=True)


# ------------------------------------------------------------------ slope

@pytest.mark.parametrize("deg,axis", [(5, "x"), (12, "y"), (25, "x"), (35, "y")])
def test_plane_recovers_a_tilted_plane(deg, axis):
    h = tilted(48, 48, deg, axis)
    sx, sy = T.plane_slopes(h, np.ones_like(h, bool), 7, CELL, 0.06, 0.35)
    got = inner(T.slope_deg(sx, sy))
    assert np.allclose(got, deg, atol=0.05)
    along, across = (sx, sy) if axis == "x" else (sy, sx)
    assert np.all(inner(along) > 0) and np.allclose(inner(across), 0, atol=1e-4)


def test_plane_does_not_depend_on_block_rows():
    rng = np.random.default_rng(1)
    h = (tilted(40, 30, 10) + rng.normal(scale=0.01, size=(40, 30))).astype(np.float32)
    known = rng.random((40, 30)) > 0.05
    a = T.plane_slopes(h, known, 3, CELL, 0.06, 0.35, block_rows=7)
    b = T.plane_slopes(h, known, 3, CELL, 0.06, 0.35, block_rows=1000)
    assert np.array_equal(a[0], b[0], equal_nan=True) and np.array_equal(a[1], b[1], equal_nan=True)


def test_slope_limit():
    under = classify(tilted(60, 60, 18))
    over = classify(tilted(60, 60, 22))
    assert np.all(inner(under.label) == T.TRAVERSABLE)
    assert np.all(inner(over.label) == T.SLOPE)


def test_equal_scaling_keeps_the_slope_and_the_labels_at_the_kart_cell_size():
    # the same 25 deg hillside, any size of site: always SLOPE, never STEP
    tm = classify(tilted(60, 60, 25))
    assert np.all(inner(tm.label) == T.SLOPE)


def test_coarse_cells_turn_a_gentle_slope_into_steps():
    # 12 deg is drivable, but at 0.2 m cells two cells away is 0.085 m higher: the step rule fires
    tm = classify(tilted(60, 60, 12, cell=0.2), cell=0.2)
    assert np.all(inner(tm.label) == T.STEP)
    assert np.all(inner(classify(tilted(60, 60, 12)).label) == T.TRAVERSABLE)


# ------------------------------------------------------------------ steps

def test_curb_is_a_step_and_does_not_tilt_the_ground_beside_it():
    h = np.zeros((60, 60), np.float32)
    h[:, 30:] = 0.10                                  # a 10 cm curb, over max_step
    tm = classify(h)
    lab = tm.label
    assert np.all(lab[10:50, 28:32] == T.STEP)        # within 2 cells of the edge, both sides
    assert np.all(lab[10:50, 10:27] == T.TRAVERSABLE)  # the robust plane ignores the curb
    assert np.all(lab[10:50, 33:50] == T.TRAVERSABLE)
    assert not np.any(lab == T.SLOPE)
    sd = T.slope_deg(tm.slope_x, tm.slope_y)
    assert np.allclose(sd[10:50, 10:22], 0, atol=1e-3)   # beyond the window: flat
    # inside the window the curb's far cells pass the first pass's allowance and tilt the plane a
    # little, as in the kart's code; it stays well under the slope limit
    assert np.nanmax(sd[10:50, 22:27]) < 12


def test_a_low_curb_is_driven_over():
    h = np.zeros((40, 40), np.float32)
    h[:, 20:] = 0.04                                  # under max_step
    assert np.all(inner(classify(h).label, 3) == T.TRAVERSABLE)


def test_unknown_cells_stay_unknown_and_count_as_obstacles_for_the_model():
    h = np.zeros((30, 30), np.float32)
    valid = np.ones_like(h, bool)
    valid[10:20, 10:20] = False
    tm = classify(h, valid)
    assert np.all(tm.label[10:20, 10:20] == T.UNKNOWN)
    assert np.all(np.isnan(tm.ground[10:20, 10:20]))
    assert np.all(T.obstacle_map(tm.label)[10:20, 10:20])
    assert not np.any(T.blocked(tm.label))            # unknown is no obstacle in the kart's field


def test_gap_rule_marks_a_narrow_unknown_riser():
    h = np.zeros((30, 30), np.float32)
    h[:, 16:] = 0.2
    valid = np.ones_like(h, bool)
    valid[:, 14:16] = False                           # the riser itself was never seen
    tm = classify(h, valid)
    assert np.all(tm.label[5:25, 14:16] == T.STEP)
    # the same hole between two grounds at one height is just unknown
    flat = classify(np.zeros_like(h), valid)
    assert np.all(flat.label[5:25, 14:16] == T.UNKNOWN)


def test_gap_rule_ignores_a_hole_wider_than_the_robot():
    h = np.zeros((30, 40), np.float32)
    h[:, 25:] = 0.2
    valid = np.ones_like(h, bool)
    valid[:, 10:25] = False                           # 0.75 m wide, the robot is 0.43 m
    assert np.all(classify(h, valid).label[5:25, 12:23] == T.UNKNOWN)


# ------------------------------------------------------------------ field

def test_field_is_distance_to_the_obstacle_cell_less_half_a_diagonal():
    label = np.full((41, 41), T.TRAVERSABLE, np.uint8)
    label[20, 20] = T.STEP
    f = T.obstacle_field(label, CELL, 2.5)
    half_diag = CELL * math.sqrt(0.5)
    assert f[20, 20] == pytest.approx(-half_diag)
    assert f[20, 30] == pytest.approx(10 * CELL - half_diag)
    assert f[10, 10] == pytest.approx(10 * CELL * math.sqrt(2) - half_diag, abs=1e-6)
    assert T.obstacle_field(label, CELL, 0.3).max() == pytest.approx(0.3)
    assert np.all(T.obstacle_field(np.full((5, 5), T.TRAVERSABLE, np.uint8), CELL, 2.5) == 2.5)


def test_robot_free_keeps_half_the_robot_width_from_obstacles():
    h = np.zeros((60, 60), np.float32)
    h[:, 30:] = 0.10
    tm = classify(h)
    free = T.robot_free(tm, CFG.robot_width_m)
    cols = np.nonzero(~free[30])[0]
    # steps at columns 28..31; half the robot's width is 0.215 m
    assert cols.min() < 28 and cols.max() > 31
    assert tm.field[30, cols.min() - 1] >= 0.215 > tm.field[30, cols.min()]


# ------------------------------------------------------------------ reach

def test_reached_stops_at_a_step_and_passes_a_ramp():
    h = np.zeros((20, 40), np.float32)
    h[:, 20:] = 0.5                                   # a wall across the grid
    assert T.reached(h, (10, 5), 0.06)[:, :20].all()
    assert not T.reached(h, (10, 5), 0.06)[:, 20:].any()
    h[8:12, 15:25] = np.linspace(0, 0.5, 10, dtype=np.float32)[None, :]   # a ramp through it
    assert T.reached(h, (10, 5), 0.06)[:, 30].all()
    g = h.copy()
    g[10, 5] = np.nan
    assert not T.reached(g, (10, 5), 0.06).any()


# ------------------------------------------------------------------ files

def test_summary_and_files(tmp_path):
    h = tilted(60, 60, 10)
    h[:, 30:] += 0.3
    valid = np.ones_like(h, bool)
    valid[:5] = False
    np.save(tmp_path / "height.npy", h)
    np.save(tmp_path / "valid.npy", valid)
    cfg = config_from_dict({"grid": {"cell_size_m": CELL}})
    res = T.run_terrain(tmp_path, cfg)
    assert not res["skipped"]
    s = res["summary"]
    assert sum(s["label_share"].values()) == pytest.approx(1.0)
    assert s["label_share"]["unknown"] == pytest.approx(5 / 60)
    assert s["label_share"]["step"] > 0 and s["window_cells"] == 7
    assert 0 < s["share_robot_free"] < 1 and 0 < s["largest_free_region_share"] <= 1
    tm = T.load_terrain(tmp_path)
    assert tm.label.dtype == np.uint8 and tm.ground.dtype == np.float32
    assert np.array_equal(np.load(tmp_path / "obstacle.npy"), T.obstacle_map(tm.label))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert T.run_terrain(tmp_path, cfg)["skipped"]
    assert T.run_terrain(tmp_path, cfg, force=True)["skipped"] is False
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}   # same inputs, same bytes
    other = config_from_dict({"grid": {"cell_size_m": CELL}, "terrain": {"max_step_m": 0.5}})
    assert not T.run_terrain(tmp_path, other)["skipped"]


def test_defaults_are_the_lab_stack_values():
    t = Config().terrain
    assert (t.robot_width_m, t.max_step_m, t.max_slope_rad, t.ground_window_m, t.step_cells) == \
        (0.43, 0.06, 0.35, 0.333, 2)
