"""One grid for everything (implementation.md 7.3).

Mapping: cell (row, col) centre in scaled metres is x = (col + .5) * cell, y = (row + .5) * cell;
the unscaled ground point is X = x / scale.xy + crop_x0, Y = y / scale.xy + crop_y0.
Height map (A2): fractional pixel (Y / mpp_ns, X / mpp_ew), cubic spline.
Aerial (A3): fractional pixel (Y / m - .5, X / m - .5); area average when shrinking.
"""
from __future__ import annotations

import gc
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from .config import config_hash, config_to_dict
from .site import RawSite, describe_raw_site, load_raw_site
from .viz import save_alignment_preview

ALIGN_PREFIXES = ("site", "scale", "grid", "validity", "align", "tiles")
_OUTPUTS = ("height.npy", "rgb.npy", "valid.npy", "tiles.jsonl", "align.meta.json", "align_preview.png")
_EPS = 1e-9


# ------------------------------------------------------------------ shape

def _crop_box(extent_ew, extent_ns, crop_m):
    if crop_m is None:
        return 0.0, 0.0, float(extent_ew), float(extent_ns)
    x0, y0, x1, y1 = (float(v) for v in crop_m)
    if not (0 <= x0 < x1 <= extent_ew + _EPS and 0 <= y0 < y1 <= extent_ns + _EPS):
        raise ValueError(f"site.crop_m {list(crop_m)} must satisfy 0 <= x0 < x1 <= {extent_ew:g} and "
                         f"0 <= y0 < y1 <= {extent_ns:g} (the site extent in metres)")
    return x0, y0, x1, y1


def grid_shape(extent_ew_m, extent_ns_m, crop_m, scale_xy, cell_size, max_cells_per_side) -> tuple[int, int]:
    """(rows, cols): whole cells inside the (cropped) scaled extent; enforces the size cap."""
    x0, y0, x1, y1 = _crop_box(extent_ew_m, extent_ns_m, crop_m)
    cols = int(math.floor((x1 - x0) * scale_xy / cell_size + _EPS))
    rows = int(math.floor((y1 - y0) * scale_xy / cell_size + _EPS))
    if rows < 1 or cols < 1:
        raise ValueError(f"grid would be empty ({rows} x {cols} cells); raise scale.xy or lower grid.cell_size_m")
    if max(rows, cols) > max_cells_per_side:
        raise ValueError(
            f"grid would be {rows} x {cols} cells, above grid.max_cells_per_side = {max_cells_per_side}; "
            f"set site.crop_m to work on part of the site, lower scale.xy, or raise grid.cell_size_m")
    return rows, cols


def _shape_for(raw: RawSite, cfg) -> tuple[int, int]:
    return grid_shape(raw.extent_ew_m, raw.extent_ns_m, cfg.site.crop_m, cfg.scale.xy,
                      cfg.grid.cell_size_m, cfg.grid.max_cells_per_side)


def _origin(raw: RawSite, cfg) -> tuple[float, float]:
    x0, y0, _, _ = _crop_box(raw.extent_ew_m, raw.extent_ns_m, cfg.site.crop_m)
    return x0, y0


def _ground_axis(n: int, cell: float, scale: float, offset: float) -> np.ndarray:
    """Unscaled ground coordinate of each cell centre along one axis."""
    return (np.arange(n, dtype=np.float64) + 0.5) * cell / scale + offset


# ------------------------------------------------------------------ height

def resample_height(raw: RawSite, shape, cfg) -> np.ndarray:
    rows, cols = shape
    x0, y0 = _origin(raw, cfg)
    X = _ground_axis(cols, cfg.grid.cell_size_m, cfg.scale.xy, x0)
    Y = _ground_axis(rows, cfg.grid.cell_size_m, cfg.scale.xy, y0)
    pc = X / raw.height_mpp_ew
    pr = Y / raw.height_mpp_ns
    coef = ndimage.spline_filter(raw.height_m, order=3, mode="nearest")
    out = np.empty((rows, cols), np.float32)
    step = max(1, int(cfg.align.chunk_rows))
    for a in range(0, rows, step):
        b = min(rows, a + step)
        rr, cc = np.meshgrid(pr[a:b], pc, indexing="ij")
        vals = ndimage.map_coordinates(coef, [rr, cc], order=3, mode="nearest", prefilter=False)
        out[a:b] = vals * cfg.scale.z
    sigma = float(cfg.grid.height_smooth_sigma_cells)
    if sigma > 0:
        out = ndimage.gaussian_filter(out, sigma, mode="nearest").astype(np.float32)
    return out


# ------------------------------------------------------------------ aerial

def _aerial_window(raw: RawSite, shape, cfg):
    """(r0, r1, c0, c1) aerial pixel window covering every cell footprint, plus a margin."""
    rows, cols = shape
    x0, y0 = _origin(raw, cfg)
    cell_u = cfg.grid.cell_size_m / cfg.scale.xy
    m = raw.aerial_mpp
    margin = 2
    s = raw.aerial_side
    return (max(0, int(math.floor(y0 / m)) - margin), min(s, int(math.ceil((y0 + rows * cell_u) / m)) + margin),
            max(0, int(math.floor(x0 / m)) - margin), min(s, int(math.ceil((x0 + cols * cell_u) / m)) + margin))


def _box_average(arr: np.ndarray, lo: np.ndarray, hi: np.ndarray, axis: int) -> np.ndarray:
    """Exact area average of ``arr`` over fractional [lo, hi) intervals along ``axis``."""
    n = arr.shape[axis]
    pad_shape = list(arr.shape)
    pad_shape[axis] = n + 1
    cum = np.zeros(pad_shape, np.float64)
    sl = [slice(None)] * arr.ndim
    sl[axis] = slice(1, None)
    np.cumsum(arr, axis=axis, dtype=np.float64, out=cum[tuple(sl)])
    shp = [1] * arr.ndim
    shp[axis] = -1

    def at(t):
        t = np.clip(t, 0.0, float(n))
        i = np.minimum(np.floor(t).astype(np.int64), n - 1)
        f = (t - i).reshape(shp)
        a = np.take(cum, i, axis=axis)
        b = np.take(cum, i + 1, axis=axis)
        return a + (b - a) * f

    width = np.maximum(np.clip(hi, 0, n) - np.clip(lo, 0, n), 1e-12)
    return (at(hi) - at(lo)) / width.reshape(shp)


def resample_rgb(raw: RawSite, shape, cfg) -> np.ndarray:
    rows, cols = shape
    x0, y0 = _origin(raw, cfg)
    cell, sc = cfg.grid.cell_size_m, cfg.scale.xy
    m = raw.aerial_mpp
    r0, r1, c0, c1 = _aerial_window(raw, shape, cfg)
    win = raw.aerial[r0:r1, c0:c1]
    X = _ground_axis(cols, cell, sc, x0)
    Y = _ground_axis(rows, cell, sc, y0)
    shrink = cell / sc / m > 1.0 + _EPS
    half = cell / sc / 2.0
    out = np.empty((rows, cols, 3), np.uint8)
    step = max(1, int(cfg.align.chunk_rows))
    for ch in range(3):
        plane = np.ascontiguousarray(win[..., ch], dtype=np.float64)
        for a in range(0, rows, step):
            b = min(rows, a + step)
            if shrink:
                tmp = _box_average(plane, (Y[a:b] - half) / m - r0, (Y[a:b] + half) / m - r0, 0)
                vals = _box_average(tmp, (X - half) / m - c0, (X + half) / m - c0, 1)
            else:
                rr, cc = np.meshgrid(Y[a:b] / m - 0.5 - r0, X / m - 0.5 - c0, indexing="ij")
                vals = ndimage.map_coordinates(plane, [rr, cc], order=1, mode="nearest")
            out[a:b, :, ch] = np.clip(np.round(vals), 0, 255).astype(np.uint8)
    return out


# ------------------------------------------------------------------ validity

def validity_mask(raw: RawSite, shape, cfg) -> np.ndarray:
    rows, cols = shape
    x0, y0 = _origin(raw, cfg)
    cell, sc = cfg.grid.cell_size_m, cfg.scale.xy
    m = raw.aerial_mpp
    r0, r1, c0, c1 = _aerial_window(raw, shape, cfg)
    win = raw.aerial[r0:r1, c0:c1]
    gray = np.all(win == cfg.site.gray_value, axis=-1)
    lab, n = ndimage.label(gray, structure=np.ones((3, 3), bool))
    bad = np.zeros(gray.shape, bool)
    if n:
        big = np.bincount(lab.ravel()) >= cfg.validity.min_gray_region_px
        big[0] = False
        bad = big[lab]
    bad |= (np.arange(r0, r1)[:, None] >= raw.aerial_real_rows) | (np.arange(c0, c1)[None, :] >= raw.aerial_real_cols)
    h, w = bad.shape
    integ = np.zeros((h + 1, w + 1), np.int32)
    integ[1:, 1:] = np.cumsum(np.cumsum(bad, axis=0, dtype=np.int32), axis=1, dtype=np.int32)

    X = _ground_axis(cols, cell, sc, x0)
    Y = _ground_axis(rows, cell, sc, y0)
    if cell / sc / m > 1.0 + _EPS:
        half = cell / sc / 2.0
        ca = np.clip(np.floor((X - half) / m + _EPS).astype(np.int64) - c0, 0, w)
        cb = np.clip(np.ceil((X + half) / m - _EPS).astype(np.int64) - c0, 0, w)
        ra = np.clip(np.floor((Y - half) / m + _EPS).astype(np.int64) - r0, 0, h)
        rb = np.clip(np.ceil((Y + half) / m - _EPS).astype(np.int64) - r0, 0, h)
        cb, rb = np.maximum(cb, ca), np.maximum(rb, ra)
        cnt = integ[rb][:, cb] - integ[ra][:, cb] - integ[rb][:, ca] + integ[ra][:, ca]
        invalid = cnt > 0
    else:
        pc = np.floor(X / m).astype(np.int64) - c0
        pr = np.floor(Y / m).astype(np.int64) - r0
        inside = ((pr >= 0) & (pr < h))[:, None] & ((pc >= 0) & (pc < w))[None, :]
        invalid = ~inside | bad[np.clip(pr, 0, h - 1)][:, np.clip(pc, 0, w - 1)]
    invalid |= ((Y < 0) | (Y > raw.extent_ns_m))[:, None] | ((X < 0) | (X > raw.extent_ew_m))[None, :]
    return ~invalid


# ------------------------------------------------------------------ site grid

@dataclass
class SiteGrid:
    name: str
    height: np.ndarray
    rgb: np.ndarray
    valid: np.ndarray
    cell_size: float
    meta: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.height.shape[0]), int(self.height.shape[1]))


def build_site_grid(raw: RawSite, cfg) -> SiteGrid:
    shape = _shape_for(raw, cfg)
    cell, sc = cfg.grid.cell_size_m, cfg.scale.xy
    meta = {
        "raw_site": describe_raw_site(raw),
        "scale_xy": float(sc),
        "scale_z": float(cfg.scale.z),
        "cell_size_m": float(cell),
        "crop_m": None if cfg.site.crop_m is None else [float(v) for v in cfg.site.crop_m],
        "grid_shape": [int(shape[0]), int(shape[1])],
        "source height samples span N grid cells east-west": float(raw.height_mpp_ew * sc / cell),
        "source height samples span N grid cells north-south": float(raw.height_mpp_ns * sc / cell),
        "aerial pixel size in grid cells": float(raw.aerial_mpp * sc / cell),
    }
    return SiteGrid(raw.name, resample_height(raw, shape, cfg), resample_rgb(raw, shape, cfg),
                    validity_mask(raw, shape, cfg), float(cell), meta)


def cut_tiles(valid, size, stride) -> list[dict]:
    valid = np.asarray(valid, bool)
    rows, cols = valid.shape
    size, stride = int(size), int(stride)
    tiles = []
    for r0 in range(0, rows - size + 1, stride):
        for c0 in range(0, cols - size + 1, stride):
            if valid[r0:r0 + size, c0:c0 + size].all():
                tiles.append({"tile_id": f"t{r0:05d}_{c0:05d}", "row0": r0, "col0": c0, "size": size})
    return tiles


# ------------------------------------------------------------------ files

def _write_npy(path: Path, arr) -> None:
    """Write via a temp file and replace. Windows refuses to replace a file that is still
    memory-mapped; when the new file has the same size the bytes are then written in place."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    try:
        os.replace(tmp, path)
        return
    except OSError as exc:
        if path.is_file() and path.stat().st_size == tmp.stat().st_size:
            with open(tmp, "rb") as src, open(path, "r+b") as dst:
                dst.write(src.read())
            tmp.unlink()
            return
        tmp.unlink()
        raise OSError(f"cannot overwrite {path} (still memory-mapped by another object?): {exc}") from exc


def save_site_grid(site_grid: SiteGrid, tiles, folder, cfg, input_files) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _write_npy(folder / "height.npy", np.asarray(site_grid.height, np.float32))
    _write_npy(folder / "rgb.npy", np.asarray(site_grid.rgb, np.uint8))
    _write_npy(folder / "valid.npy", np.asarray(site_grid.valid, bool))
    with open(folder / "tiles.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for t in tiles:
            f.write(json.dumps(t, sort_keys=True) + "\n")
    full = config_to_dict(cfg)
    meta = {
        "name": site_grid.name,
        "cell_size": float(site_grid.cell_size),
        "config": {k: full[k] for k in ALIGN_PREFIXES},
        "config_hash": config_hash(cfg, ALIGN_PREFIXES),
        "input_files": sorted(os.path.basename(str(p)) for p in input_files),
        "grid_meta": site_grid.meta,
    }
    with open(folder / "align.meta.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, sort_keys=True, indent=2)
        f.write("\n")
    save_alignment_preview(site_grid, folder / "align_preview.png", cfg)


def load_site_grid(folder) -> tuple[SiteGrid, list[dict]]:
    folder = Path(folder)
    meta = json.loads((folder / "align.meta.json").read_text(encoding="utf-8"))
    sg = SiteGrid(
        name=meta["name"],
        height=np.load(folder / "height.npy", mmap_mode="r"),
        rgb=np.load(folder / "rgb.npy", mmap_mode="r"),
        valid=np.load(folder / "valid.npy", mmap_mode="r"),
        cell_size=float(meta["cell_size"]),
        meta=meta["grid_meta"],
    )
    lines = (folder / "tiles.jsonl").read_text(encoding="utf-8").splitlines()
    return sg, [json.loads(line) for line in lines if line.strip()]


def _input_names(site_folder) -> list[str]:
    folder = Path(site_folder)
    names = [p.name for p in folder.glob("*.world")]
    if (folder / "model.sdf").is_file():
        names.append("model.sdf")
    return sorted(names) + ["height_map.png", "aerial.png"]


def run_align(site_folder, out_folder, cfg, force=False) -> tuple[SiteGrid, list[dict]]:
    out = Path(out_folder)
    meta_path = out / "align.meta.json"
    if not force and meta_path.is_file() and all((out / n).is_file() for n in _OUTPUTS):
        try:
            recorded = json.loads(meta_path.read_text(encoding="utf-8")).get("config_hash")
        except (OSError, ValueError):
            recorded = None
        if recorded == config_hash(cfg, ALIGN_PREFIXES):
            return load_site_grid(out)
    gc.collect()  # drop unreferenced memmaps of the files about to be rewritten
    raw = load_raw_site(site_folder, cfg)
    sg = build_site_grid(raw, cfg)
    tiles = cut_tiles(sg.valid, cfg.tiles.size_cells, cfg.tiles.stride_cells)
    save_site_grid(sg, tiles, out, cfg, _input_names(site_folder))
    return sg, tiles
