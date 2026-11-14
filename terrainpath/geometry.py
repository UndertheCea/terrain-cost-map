"""Slope, step, geometric cost and blocked cells (implementation.md 7.4).

Pure array functions plus ``run_geometry``, the file wrapper for ``data/<site>/``.
Grids are ``[row, col]``, row 0 north; heights in metres, float32 outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from terrainpath.config import Config, config_hash, config_to_dict

GEOMETRY_PREFIXES = ("grid.cell_size_m", "kart", "geometry")
# Height depends on the alignment stage, so its settings are part of the hash too.
ALIGN_PREFIXES = ("site", "scale", "grid", "validity", "align")
META_NAME = "geometry.meta.json"
INPUT_FILES = ("height.npy", "valid.npy")
OUTPUT_FILES = ("slope_deg.npy", "step_m.npy", "geom_cost.npy", "blocked.npy",
                "blocked_inflated.npy")
SLOPE_PERCENTILES = (50, 90, 99)


def slope_map(height: np.ndarray, cell_size: float) -> np.ndarray:
    """Slope in degrees from central-difference gradients (one-sided at edges)."""
    h = np.asarray(height, dtype=np.float64)
    dz_dr, dz_dc = np.gradient(h, cell_size)
    return np.degrees(np.arctan(np.hypot(dz_dr, dz_dc))).astype(np.float32)


def step_map(height: np.ndarray) -> np.ndarray:
    """Largest height change per cell length to any of the 8 neighbours, metres.

    A diagonal neighbour is sqrt(2) cells away, so its difference is divided by sqrt(2).
    Without that, the same smooth slope reads 41 % higher when it faces a diagonal, and
    ``kart.max_step_m`` becomes a second, stricter slope limit (spec note N1).
    """
    h = np.asarray(height, dtype=np.float32)
    p = np.pad(h, 1, mode="edge")
    rows, cols = h.shape
    out = np.zeros_like(h)
    inv_diag = np.float32(1.0 / np.sqrt(2.0))
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nb = p[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
            diff = np.abs(h - nb)
            if dr and dc:
                diff *= inv_diag
            np.maximum(out, diff, out=out)
    return out


def step_limit_as_slope_deg(max_step_m: float, cell_size: float) -> float:
    """Slope of smooth ground at which the step limit starts to block: atan(step / cell).

    If this is below ``kart.max_slope_deg``, the step limit is the real slope limit.
    """
    return float(np.degrees(np.arctan(max_step_m / cell_size)))


def geometry_cost(slope_deg: np.ndarray, step_m: np.ndarray, kart_cfg, power: float) -> np.ndarray:
    """``min(slope / max_slope, 1) ** power``; 1 where slope >= max or step > max step."""
    slope = np.asarray(slope_deg)
    frac = np.minimum(slope.astype(np.float64) / kart_cfg.max_slope_deg, 1.0)
    cost = frac ** power
    over = (slope >= kart_cfg.max_slope_deg) | (np.asarray(step_m) > kart_cfg.max_step_m)
    cost = np.where(over, 1.0, cost)
    return np.clip(cost, 0.0, 1.0).astype(np.float32)


def blocked_mask(slope_deg: np.ndarray, step_m: np.ndarray, valid: np.ndarray, kart_cfg) -> np.ndarray:
    """True where slope or step exceeds its limit, or the cell is not valid."""
    return ((np.asarray(slope_deg) > kart_cfg.max_slope_deg)
            | (np.asarray(step_m) > kart_cfg.max_step_m)
            | ~np.asarray(valid, dtype=bool))


def inflate_mask(mask: np.ndarray, radius_m: float, cell_size: float) -> np.ndarray:
    """Grow True cells by a disc: offsets with (dr^2 + dc^2) * cell^2 <= radius^2."""
    mask = np.asarray(mask, dtype=bool)
    n = int(np.floor(radius_m / cell_size + 1e-9))
    if n <= 0 or not mask.any():
        return mask.copy()
    off = np.arange(-n, n + 1)
    dr, dc = np.meshgrid(off, off, indexing="ij")
    footprint = (dr ** 2 + dc ** 2) * cell_size ** 2 <= radius_m ** 2 * (1 + 1e-9)
    return ndimage.binary_dilation(mask, structure=footprint, border_value=0)


def geometry_summary(slope, step, blocked, blocked_inflated) -> dict:
    """Plain-float summary for the metadata and the runner."""
    slope = np.asarray(slope)
    pct = np.percentile(slope, SLOPE_PERCENTILES) if slope.size else [0.0] * len(SLOPE_PERCENTILES)
    return {
        "share_blocked": float(np.mean(blocked)) if np.size(blocked) else 0.0,
        "share_blocked_inflated": float(np.mean(blocked_inflated)) if np.size(blocked_inflated) else 0.0,
        "slope_deg_percentiles": {str(p): float(v) for p, v in zip(SLOPE_PERCENTILES, pct)},
        "max_step_m": float(np.max(step)) if np.size(step) else 0.0,
    }


def _config_values(cfg: Config, prefixes) -> dict:
    out = {}
    d = config_to_dict(cfg)
    for p in prefixes:
        node = d
        for part in p.split("."):
            node = node[part]
        out[p] = node
    return out


def _load_outputs(folder: Path) -> dict:
    return {n[:-4]: np.load(folder / n) for n in OUTPUT_FILES}


def run_geometry(site_folder_data, cfg: Config, force: bool = False) -> dict:
    """Compute and write geometry grids in ``data/<site>/``; skip if up to date.

    Returns the arrays by name (``slope_deg``, ``step_m``, ``geom_cost``, ``blocked``,
    ``blocked_inflated``) plus ``summary`` (dict) and ``skipped`` (bool).
    """
    folder = Path(site_folder_data)
    meta_path = folder / META_NAME
    digest = config_hash(cfg, GEOMETRY_PREFIXES + ALIGN_PREFIXES)
    if not force and meta_path.exists() and all((folder / n).exists() for n in OUTPUT_FILES):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("config_hash") == digest:
            res = _load_outputs(folder)
            res["summary"] = meta["summary"]
            res["skipped"] = True
            return res

    height = np.load(folder / "height.npy", mmap_mode="r")
    valid = np.load(folder / "valid.npy", mmap_mode="r")
    cell = cfg.grid.cell_size_m
    slope = slope_map(height, cell)
    step = step_map(height)
    cost = geometry_cost(slope, step, cfg.kart, cfg.geometry.slope_power)
    blocked = blocked_mask(slope, step, valid, cfg.kart)
    inflated = inflate_mask(blocked, cfg.kart.inflate_radius_m, cell)
    summary = geometry_summary(slope, step, blocked, inflated)

    res = {"slope_deg": slope, "step_m": step, "geom_cost": cost,
           "blocked": blocked, "blocked_inflated": inflated}
    for name, arr in res.items():
        np.save(folder / f"{name}.npy", arr)
    meta = {
        "stage": "geometry",
        "config_hash": digest,
        "config": _config_values(cfg, GEOMETRY_PREFIXES),
        "inputs": sorted(INPUT_FILES),
        "outputs": sorted(OUTPUT_FILES),
        "summary": summary,
    }
    meta_path.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    res["summary"] = summary
    res["skipped"] = False
    return res
