"""Classified height map and obstacle field: the kart's own traversability rules on a height grid.

The rules are those of the lab navigation stack, ``erl_gpu_maps/reach.py`` (``terrain_cuda.py``
holds the same steps as CUDA kernels), written again here in numpy from their description. That
code reads a 3D map and the robot's track; this reads one height per cell, so only the steps that
exist on a single-level height grid are here:

ground   Each known cell's height becomes the median of the known cells within
         ``terrain.ground_window_m`` (the 3 x 3 cells when the window is one cell or none).
hazards  A known cell is a STEP where a known cell within ``terrain.step_cells`` (a square) differs
         by more than ``terrain.max_step_m`` on the median ground; else a SLOPE where the plane
         fitted to the ground in its window is steeper than ``terrain.max_slope_rad``. The fit is
         robust, three least-squares passes: the first on the cells within max_step plus
         max_slope's rise over their distance of the cell's own height, the next two on the cells
         within max_step of the last plane, so a curb beside a cell does not tilt it. A fit that
         keeps fewer than 6 cells gives no slope.
gaps     A cell without ground is a STEP where the nearest ground on each side along a row, a
         column or a diagonal lies within the robot's width of the other and more than max_step
         from it.
field    Distance in metres from each cell's centre to the nearest obstacle cell (STEP, SLOPE,
         RAISED), less half a cell's diagonal, capped at ``terrain.field_cap_m``. The robot's centre
         fits where the field is at least half the robot's width.

Not here, because a height grid cannot hold them: several ground levels in one cell (candidates,
levels, layers), surfaces in the band above the ground (RAISED, and LOW below it), the proof and
the "driven" rule from the robot's track. ``reached`` gives the flood's answer for one start cell.
RAISED and LOW keep their codes so maps from the real kart can use the same files.

Grids are ``[row, col]``; x runs east along columns and y south along rows, so ``slope_x`` is the
ground's rise per metre eastward and ``slope_y`` its rise per metre southward.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from terrainpath.config import Config, config_hash, config_to_dict

UNKNOWN, TRAVERSABLE, STEP, SLOPE, RAISED, LOW = range(6)  # a cell's label, reach.py's codes
LABEL_NAMES = ("unknown", "traversable", "step", "slope", "raised", "low")
MIN_PLANE_CELLS = 6      # a plane pass keeping fewer cells gives no slope
MIN_PLANE_DET = 1e-12    # a plane pass whose normal equations are this close to singular gives none

TERRAIN_PREFIXES = ("grid.cell_size_m", "terrain")
ALIGN_PREFIXES = ("site", "scale", "grid", "validity", "align")
META_NAME = "terrain.meta.json"
INPUT_FILES = ("height.npy", "valid.npy")
OUTPUT_FILES = ("ground.npy", "label.npy", "obstacle.npy", "field.npy", "slope_x.npy", "slope_y.npy")
SLOPE_PERCENTILES = (50, 90, 99)


class TerrainMap(NamedTuple):
    """One site's classified height map, each array ``[rows, cols]``."""

    ground: np.ndarray    # float32 m, the median ground; NaN unknown
    label: np.ndarray     # uint8, the codes above
    field: np.ndarray     # float32 m, distance to the nearest obstacle cell (see the module text)
    slope_x: np.ndarray   # float32, rise per m eastward; NaN where no plane was fitted
    slope_y: np.ndarray   # float32, rise per m southward


# ------------------------------------------------------------------ windows

def disk_offsets(radius_cells: float) -> np.ndarray:
    """``[M, 2]`` offsets (d_row, d_col) within ``radius_cells``, row by row."""
    r = int(math.floor(radius_cells))
    return np.array([(dr, dc) for dr in range(-r, r + 1) for dc in range(-r, r + 1)
                     if dr * dr + dc * dc <= radius_cells * radius_cells], dtype=np.int64)


def window_offsets(cells: int) -> np.ndarray:
    """The ground's window round a cell: the disk of ``cells``, the 3 x 3 for one cell or none."""
    if cells <= 1:
        return np.array([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)], dtype=np.int64)
    return disk_offsets(cells)


def window_cells(ground_window_m: float, cell_size: float) -> int:
    """The window's radius in cells: the metres over the cell size, rounded; 0 for none."""
    if not (math.isfinite(ground_window_m) and ground_window_m > 0):
        return 0
    return int(round(ground_window_m / cell_size))


def step_rule_slope_deg(max_step_m: float, step_cells: int, cell_size: float) -> float:
    """The slope of smooth ground at which the step rule starts to mark cells.

    The rule compares a cell with those up to ``step_cells`` away in a square, so the farthest is
    ``step_cells`` diagonals off. If this is below the slope limit, the step rule, which depends on
    the cell size, is the real slope limit and SLOPE cells never appear.
    """
    return math.degrees(math.atan(max_step_m / (step_cells * cell_size * math.sqrt(2.0))))


# ------------------------------------------------------------------ ground

def median_ground(height: np.ndarray, known: np.ndarray, cells: int, block_rows: int = 256) -> np.ndarray:
    """Each known cell's median over the known cells of its window; NaN for unknown cells.

    The median of an even count is the lower of the two middle values, as in the kart's code.
    """
    a = np.where(np.asarray(known, bool), np.asarray(height, np.float32), np.float32(np.nan))
    off = window_offsets(cells)
    r = int(np.abs(off).max())
    rows, cols = a.shape
    pad = np.pad(a, r, mode="constant", constant_values=np.nan)
    out = np.empty_like(a)
    for r0 in range(0, rows, block_rows):
        r1 = min(rows, r0 + block_rows)
        win = np.stack([pad[r + dr + r0:r + dr + r1, r + dc:r + dc + cols] for dr, dc in off])
        win.sort(axis=0)                                  # NaN sorts last
        n = np.count_nonzero(~np.isnan(win), axis=0)
        pick = np.maximum(n - 1, 0) // 2
        out[r0:r1] = np.take_along_axis(win, pick[None], axis=0)[0]
    out[np.isnan(a)] = np.nan
    return out


# ------------------------------------------------------------------ slope

def plane_slopes(ground: np.ndarray, known: np.ndarray, cells: int, cell_size: float,
                 max_step: float, max_slope: float, block_rows: int = 256):
    """(slope_x, slope_y): the gradient of the plane fitted robustly to each known cell's window.

    Per cell, ``h - h0 ~ a + bx x + by y`` over the known cells at the window's offsets, h0 the
    cell's own height. NaN where the cell is not known or a pass fails (module text).
    """
    g = np.asarray(ground, np.float64)
    known = np.asarray(known, bool)
    rows, cols = g.shape
    off = window_offsets(cells)
    r = int(np.abs(off).max())
    xs, ys = off[:, 1] * cell_size, off[:, 0] * cell_size
    lims = math.tan(max_slope) * np.hypot(xs, ys)
    gp = np.pad(g, r, mode="constant", constant_values=np.nan)
    kp = np.pad(known, r, mode="constant", constant_values=False)
    sx_out = np.full((rows, cols), np.nan, np.float32)
    sy_out = np.full((rows, cols), np.nan, np.float32)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for r0 in range(0, rows, block_rows):
            r1 = min(rows, r0 + block_rows)
            h0 = g[r0:r1]
            ok = known[r0:r1].copy()
            a = bx = by = np.zeros_like(h0)
            for p in range(3):
                s = np.zeros((9,) + h0.shape)             # s0 sx sy sxx sxy syy sh sxh syh
                for (dr, dc), x, y, lim in zip(off, xs, ys, lims):
                    q = (slice(r + dr + r0, r + dr + r1), slice(r + dc, r + dc + cols))
                    v = gp[q] - h0
                    resid = np.abs(v) - lim if p == 0 else np.abs(v - (a + bx * x + by * y))
                    w = kp[q] & (resid <= max_step)       # NaN: False
                    vw = np.where(w, v, 0.0)
                    s[0] += w
                    s[1] += w * x
                    s[2] += w * y
                    s[3] += w * (x * x)
                    s[4] += w * (x * y)
                    s[5] += w * (y * y)
                    s[6] += vw
                    s[7] += vw * x
                    s[8] += vw * y
                s0, sx, sy, sxx, sxy, syy, sh, sxh, syh = s
                ok &= s0 >= MIN_PLANE_CELLS
                # normal equations [s0 sx sy; sx sxx sxy; sy sxy syy] [a bx by]' = [sh sxh syh]'
                m1 = sxx * syy - sxy * sxy
                m2 = sx * syy - sxy * sy
                m3 = sx * sxy - sxx * sy
                det = s0 * m1 - sx * m2 + sy * m3
                ok &= np.abs(det) > MIN_PLANE_DET
                da = sh * m1 - sx * (sxh * syy - sxy * syh) + sy * (sxh * sxy - sxx * syh)
                dx = s0 * (sxh * syy - syh * sxy) - sh * m2 + sy * (sx * syh - sxh * sy)
                dy = s0 * (sxx * syh - sxy * sxh) - sx * (sx * syh - sxh * sy) + sh * m3
                a, bx, by = da / det, dx / det, dy / det
            sx_out[r0:r1] = np.where(ok, bx, np.nan)
            sy_out[r0:r1] = np.where(ok, by, np.nan)
    return sx_out, sy_out


def slope_deg(slope_x: np.ndarray, slope_y: np.ndarray) -> np.ndarray:
    """The plane's steepness in degrees; NaN where no plane was fitted."""
    return np.degrees(np.arctan(np.hypot(slope_x, slope_y))).astype(np.float32)


# ------------------------------------------------------------------ labels

def hazards(ground, label, skirt, cell_size, max_step, max_slope, cells, step_cells, block_rows=256):
    """(label with the steps and slopes, slope_x, slope_y) on the median ground (module text).

    ``skirt`` marks cells beside surfaces above the ground; they are no ground for the rules and
    no hazard of their own. A height grid has none, so callers here pass all False.
    """
    ground = np.asarray(ground, np.float32)
    label = np.asarray(label, np.uint8)
    known = (label == TRAVERSABLE) & ~np.isnan(ground) & ~np.asarray(skirt, bool)
    size = 2 * int(step_cells) + 1
    hi = ndimage.maximum_filter(np.where(known, ground, -np.inf), size=size, mode="constant", cval=-np.inf)
    lo = ndimage.minimum_filter(np.where(known, ground, np.inf), size=size, mode="constant", cval=np.inf)
    with np.errstate(invalid="ignore"):
        step = known & ((hi - ground > max_step) | (ground - lo > max_step))
        sx, sy = plane_slopes(ground, known, cells, cell_size, max_step, max_slope, block_rows)
        slope = known & (sx.astype(np.float64) ** 2 + sy.astype(np.float64) ** 2 > math.tan(max_slope) ** 2)
    out = label.copy()
    out[step] = STEP
    out[slope & ~step] = SLOPE
    return out, sx, sy


def _shifted(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """``out[r, c] = a[r + dr, c + dc]``, NaN off the grid."""
    rows, cols = a.shape
    out = np.full_like(a, np.nan)
    rs, rd = (slice(dr, rows), slice(0, rows - dr)) if dr >= 0 else (slice(0, rows + dr), slice(-dr, rows))
    cs, cd = (slice(dc, cols), slice(0, cols - dc)) if dc >= 0 else (slice(0, cols + dc), slice(-dc, cols))
    if abs(dr) < rows and abs(dc) < cols:
        out[rd, cd] = a[rs, cs]
    return out


def gaps(ground, label, cell_size, max_step, half_width) -> np.ndarray:
    """Bool grid: the unknown cells of a gap narrower than the robot between two grounds more than
    ``max_step`` apart, looking along a row, a column and both diagonals."""
    ground = np.asarray(ground, np.float32)
    width = 2.0 * half_width
    out = np.zeros(ground.shape, bool)
    with np.errstate(invalid="ignore"):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (-1, 1)):
            unit = math.hypot(dr, dc) * cell_size
            sides = []
            for sign in (1, -1):
                val = np.full_like(ground, np.nan)
                dist = np.full(ground.shape, np.inf, np.float32)
                k = 1
                while k * unit <= width:
                    sh = _shifted(ground, sign * k * dr, sign * k * dc)   # the ground k cells that way
                    take = np.isnan(val) & ~np.isnan(sh)
                    val = np.where(take, sh, val)
                    dist = np.where(take, np.float32(k * unit), dist)
                    k += 1
                sides.append((val, dist))
            (a, da), (b, db) = sides
            out |= (da + db <= width + cell_size) & (np.abs(a - b) > max_step)
    return out & (np.asarray(label) == UNKNOWN)


def blocked(label: np.ndarray) -> np.ndarray:
    """Bool grid: the labels that are obstacles in the field (STEP, SLOPE, RAISED)."""
    label = np.asarray(label)
    return (label == STEP) | (label == SLOPE) | (label == RAISED)


def obstacle_map(label: np.ndarray) -> np.ndarray:
    """Bool grid, the model's obstacle input: obstacles plus ground that is not known.

    The kart's planner does not drive onto unknown ground either, though its field does not count
    it as an obstacle. LOW is ground below a drop that nothing reaches; a height grid makes none.
    """
    label = np.asarray(label)
    return blocked(label) | (label == UNKNOWN) | (label == LOW)


def obstacle_field(label: np.ndarray, cell_size: float, cap_m: float) -> np.ndarray:
    """Distance from each cell's centre to the nearest obstacle cell, less half a cell's diagonal,
    at most ``cap_m``; negative inside an obstacle cell. Float32 metres."""
    bad = blocked(label)
    if not bad.any():
        return np.full(bad.shape, cap_m, np.float32)
    d = ndimage.distance_transform_edt(~bad, sampling=cell_size)
    return np.minimum(d - cell_size * math.sqrt(0.5), cap_m).astype(np.float32)


def reached(ground: np.ndarray, start_cell, max_step: float) -> np.ndarray:
    """Bool grid: the ground reached from ``start_cell`` (row, col) by steps of at most ``max_step``
    between 4-neighbouring cells, the kart's flood on one level. All False if the start has none."""
    g = np.asarray(ground, np.float64)
    rows, cols = g.shape
    idx = np.arange(rows * cols).reshape(rows, cols)
    us, vs = [], []
    with np.errstate(invalid="ignore"):
        for a, b, ia, ib in ((g[:, :-1], g[:, 1:], idx[:, :-1], idx[:, 1:]),
                             (g[:-1], g[1:], idx[:-1], idx[1:])):
            m = np.abs(a - b) <= max_step                 # NaN: False
            us.append(ia[m])
            vs.append(ib[m])
    u, v = np.concatenate(us), np.concatenate(vs)
    graph = coo_matrix((np.ones(len(u), np.int8), (u, v)), shape=(rows * cols, rows * cols))
    comp = connected_components(graph, directed=False)[1].reshape(rows, cols)
    r, c = int(start_cell[0]), int(start_cell[1])
    if np.isnan(g[r, c]):
        return np.zeros((rows, cols), bool)
    return (comp == comp[r, c]) & ~np.isnan(g)


# ------------------------------------------------------------------ whole map

def classify(height, valid, cell_size: float, terrain_cfg) -> TerrainMap:
    """The classified height map of one height grid (module text). ``valid`` False is unknown."""
    t = terrain_cfg
    known0 = np.asarray(valid, bool) & np.isfinite(np.asarray(height))
    cells = window_cells(t.ground_window_m, cell_size)
    ground = median_ground(height, known0, cells, t.block_rows)
    label = np.where(known0, TRAVERSABLE, UNKNOWN).astype(np.uint8)
    skirt = np.zeros(label.shape, bool)
    label, sx, sy = hazards(ground, label, skirt, cell_size, t.max_step_m, t.max_slope_rad, cells,
                            t.step_cells, t.block_rows)
    label = np.where(gaps(ground, label, cell_size, t.max_step_m, 0.5 * t.robot_width_m), STEP,
                     label).astype(np.uint8)
    return TerrainMap(ground, label, obstacle_field(label, cell_size, t.field_cap_m), sx, sy)


def robot_free(tm: TerrainMap, robot_width_m: float) -> np.ndarray:
    """Bool grid: where the robot's centre fits. The field is at least half the robot's width and
    the ground is known."""
    return (tm.field >= 0.5 * robot_width_m) & ~obstacle_map(tm.label)


def largest_free_share(free: np.ndarray) -> float:
    """Share of the free cells in the largest 8-connected free region: how much of the open ground
    one start can reach."""
    free = np.asarray(free, bool)
    n = int(free.sum())
    if not n:
        return 0.0
    lab, k = ndimage.label(free, structure=np.ones((3, 3), bool))
    return float(np.bincount(lab.ravel())[1:].max() / n) if k else 0.0


def terrain_summary(tm: TerrainMap, cell_size: float, terrain_cfg) -> dict:
    """Plain-float summary for the metadata, the runner and the site comparison."""
    n = tm.label.size
    shares = {name: float(np.count_nonzero(tm.label == code) / n) if n else 0.0
              for code, name in enumerate(LABEL_NAMES)}
    sd = slope_deg(tm.slope_x, tm.slope_y)
    fin = sd[np.isfinite(sd)]
    pct = np.percentile(fin, SLOPE_PERCENTILES) if fin.size else [float("nan")] * len(SLOPE_PERCENTILES)
    free = robot_free(tm, terrain_cfg.robot_width_m)
    known = np.isfinite(tm.ground)
    relief = float(np.nanmax(tm.ground) - np.nanmin(tm.ground)) if known.any() else 0.0
    return {
        "label_share": shares,
        "share_obstacle": float(np.mean(obstacle_map(tm.label))) if n else 0.0,
        "share_robot_free": float(np.mean(free)) if n else 0.0,
        "largest_free_region_share": largest_free_share(free),
        "slope_deg_percentiles": {str(p): float(v) for p, v in zip(SLOPE_PERCENTILES, pct)},
        "relief_m": relief,
        "window_cells": window_cells(terrain_cfg.ground_window_m, cell_size),
        "step_rule_slope_deg": step_rule_slope_deg(terrain_cfg.max_step_m, terrain_cfg.step_cells, cell_size),
        "max_slope_deg": math.degrees(terrain_cfg.max_slope_rad),
    }


# ------------------------------------------------------------------ files

def _config_values(cfg: Config, prefixes) -> dict:
    out = {}
    d = config_to_dict(cfg)
    for p in prefixes:
        node = d
        for part in p.split("."):
            node = node[part]
        out[p] = node
    return out


def load_terrain(folder) -> TerrainMap:
    """Read a site's classified height map from ``data/<site>/``."""
    folder = Path(folder)
    return TerrainMap(*(np.load(folder / f"{n}.npy") for n in ("ground", "label", "field", "slope_x", "slope_y")))


def run_terrain(site_folder_data, cfg: Config, force: bool = False) -> dict:
    """Compute and write the classified height map in ``data/<site>/``; skip if up to date.

    Writes ``ground.npy``, ``label.npy``, ``obstacle.npy`` (the model's obstacle input),
    ``field.npy``, ``slope_x.npy``, ``slope_y.npy`` and ``terrain.meta.json``. Returns
    ``{"summary": dict, "skipped": bool}``.
    """
    folder = Path(site_folder_data)
    meta_path = folder / META_NAME
    digest = config_hash(cfg, TERRAIN_PREFIXES + ALIGN_PREFIXES)
    if not force and meta_path.exists() and all((folder / n).exists() for n in OUTPUT_FILES):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("config_hash") == digest:
            return {"summary": meta["summary"], "skipped": True}

    height = np.load(folder / "height.npy")
    valid = np.load(folder / "valid.npy")
    cell = cfg.grid.cell_size_m
    tm = classify(height, valid, cell, cfg.terrain)
    summary = terrain_summary(tm, cell, cfg.terrain)
    arrays = {"ground": tm.ground, "label": tm.label, "obstacle": obstacle_map(tm.label),
              "field": tm.field, "slope_x": tm.slope_x, "slope_y": tm.slope_y}
    for name, arr in arrays.items():
        np.save(folder / f"{name}.npy", arr)
    meta = {
        "stage": "terrain",
        "config_hash": digest,
        "config": _config_values(cfg, TERRAIN_PREFIXES),
        "label_codes": {name: code for code, name in enumerate(LABEL_NAMES)},
        "inputs": sorted(INPUT_FILES),
        "outputs": sorted(OUTPUT_FILES),
        "summary": summary,
    }
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    return {"summary": summary, "skipped": False}
