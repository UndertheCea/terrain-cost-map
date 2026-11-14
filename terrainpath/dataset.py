"""Dataset: training samples for one round (index of route records + slices cut at load time)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .config import config_hash, rng_for
from .expert import (QUERIES_NAME, ROUTES_NAME, is_clear, rasterise_keepout_tile,
                     to_tile_frame)
from .fusion import obstacle_map

DATASET_PREFIXES = ("dataset", "expert.smooth.cost_margin", "expert.valid_sample_frac")
INDEX_NAME = "index.jsonl"
REPORT_NAME = "report.json"
TILES_NAME = "tiles.jsonl"
_ENDS_TOL_M = 1e-3     # polylines are rounded to 1e-4 m
_ENDS_TOL_UV = 1e-5


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _site_folder(cfg, site: str) -> Path:
    return Path(cfg.paths.data_dir) / site


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------- index

def build_index(sites: dict, round: int, cfg) -> list[dict]:
    """One record per route of ``round`` for every site of ``sites`` ({split: [site names]})."""
    cell = cfg.grid.cell_size_m
    out: list[dict] = []
    for split, names in sites.items():
        for site in names:
            folder = _site_folder(cfg, site)
            rpath = folder / f"round_{int(round)}" / ROUTES_NAME
            if not rpath.is_file():
                raise FileNotFoundError(f"{rpath} not found: run the expert for round {int(round)} first")
            tiles = {t["tile_id"]: t for t in _read_jsonl(folder / TILES_NAME)}
            queries = {q["query_id"]: q for q in _read_jsonl(folder / QUERIES_NAME)}
            for r in _read_jsonl(rpath):
                t, q = tiles[r["tile_id"]], queries[r["query_id"]]
                origin = np.array([t["col0"] * cell, t["row0"] * cell])
                se = to_tile_frame([np.asarray(q["start_xy"]) - origin,
                                    np.asarray(q["goal_xy"]) - origin], t["size"], cell)
                out.append({
                    "split": split, "site": site, "round": int(r["round"]),
                    "tile_id": r["tile_id"], "row0": int(t["row0"]), "col0": int(t["col0"]),
                    "size": int(t["size"]), "query_id": r["query_id"], "route_id": r["route_id"],
                    "presets": list(r["presets"]), "is_shortest": bool(r["is_shortest"]),
                    "train": not bool(r["is_shortest"]),
                    "start_uv": [float(x) for x in se[0]], "goal_uv": [float(x) for x in se[1]],
                    "waypoints_uv": r["waypoints_uv"],
                    "keepout": [list(map(int, k)) for k in q["keepout"]],
                })
    return out


# ------------------------------------------------------------------------------ pieces

def normalise_height(tile, cfg) -> np.ndarray:
    """Subtract the tile mean, divide by ``cfg.dataset.height_norm_m`` (float32)."""
    a = np.asarray(tile, dtype=np.float64)
    return ((a - a.mean()) / cfg.dataset.height_norm_m).astype(np.float32)


def rasterise_keepout(rects, tile_shape) -> np.ndarray:
    """bool mask of half-open tile-cell rectangles ``[r0, c0, r1, c1)``."""
    h, w = tile_shape
    if h != w:
        raise ValueError(f"tiles are square, got shape {tuple(tile_shape)}")
    return rasterise_keepout_tile(rects, int(h))


def _open_site(site: str, cfg, cache: dict | None) -> dict:
    if cache is not None and site in cache:
        return cache[site]
    folder = _site_folder(cfg, site)
    ras = {"height": np.load(folder / "height.npy", mmap_mode="r"),
           "rgb": np.load(folder / "rgb.npy", mmap_mode="r"),
           "blocked": np.load(folder / "blocked.npy", mmap_mode="r")}
    if cache is not None:
        cache[site] = ras
    return ras


def load_sample(record: dict, cfg, with_rgb: bool = True, symmetry: int = 0,
                site_cache: dict | None = None) -> dict:
    ras = _open_site(record["site"], cfg, site_cache)
    s = int(record["size"])
    win = (slice(record["row0"], record["row0"] + s), slice(record["col0"], record["col0"] + s))
    keep = rasterise_keepout(record["keepout"], (s, s))
    sample = {
        "height": normalise_height(np.asarray(ras["height"][win]), cfg),
        "obstacle": obstacle_map(np.asarray(ras["blocked"][win]), keep),
        "start_uv": np.asarray(record["start_uv"], dtype=np.float32),
        "goal_uv": np.asarray(record["goal_uv"], dtype=np.float32),
        "waypoints": np.asarray(record["waypoints_uv"], dtype=np.float32).reshape(-1, 2),
        "site": record["site"], "tile_id": record["tile_id"], "query_id": record["query_id"],
        "route_id": record["route_id"], "split": record["split"], "train": bool(record["train"]),
        "symmetry": 0,
    }
    if with_rgb:
        sample["rgb"] = np.array(ras["rgb"][win], dtype=np.uint8)
    return apply_symmetry(sample, symmetry)


# ----------------------------------------------------------------------------- symmetry

_MAPS = ("height", "obstacle", "rgb")
_COORDS = ("start_uv", "goal_uv", "waypoints")


def _rot_uv(uv: np.ndarray, k: int) -> np.ndarray:
    """k quarter turns as ``np.rot90``: one turn maps (u, v) -> (v, -u)."""
    u, v = uv[..., 0], uv[..., 1]
    for _ in range(k % 4):
        u, v = v, -u
    return np.stack([u, v], axis=-1)


def apply_symmetry(sample: dict, k: int) -> dict:
    """Dihedral symmetry ``k`` in 0..7 applied to every map and coordinate (returns a new dict).

    k in 0..3: ``np.rot90(map, k)``; k in 4..7: swap rows/cols, then rot90 by k-4.
    On (u, v) (u along columns, v along rows): one rot90 turn is (u, v) -> (v, -u) and the
    transpose is (u, v) -> (v, u), so
    k=0 (u, v); 1 (v, -u); 2 (-u, -v); 3 (-v, u); 4 (v, u); 5 (u, -v); 6 (-v, -u); 7 (-u, v).
    ``sample["symmetry"]`` is set to ``k``.
    """
    k = int(k)
    if not 0 <= k <= 7:
        raise ValueError(f"symmetry index must be in 0..7, got {k}")
    out = dict(sample)
    transpose, turns = k >= 4, k % 4
    for name in _MAPS:
        if name in sample:
            a = np.asarray(sample[name])
            if transpose:
                a = np.swapaxes(a, 0, 1)
            out[name] = np.ascontiguousarray(np.rot90(a, turns, axes=(0, 1)))
    for name in _COORDS:
        if name in sample:
            a = np.asarray(sample[name])
            b = a[..., ::-1] if transpose else a
            out[name] = np.ascontiguousarray(_rot_uv(b, turns)).astype(a.dtype, copy=False)
    out["symmetry"] = k
    return out


# ------------------------------------------------------------------------------ iterator

def iter_samples(round: int, split: str, cfg, with_rgb: bool = True, augment: bool = False,
                 include_baselines: bool = False, epoch: int = 0):
    path = Path(cfg.paths.data_dir) / "dataset" / f"round_{int(round)}" / INDEX_NAME
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run run_dataset first")
    cache: dict = {}
    for rec in _read_jsonl(path):
        if rec["split"] != split or not (include_baselines or rec["train"]):
            continue
        k = 0
        if augment:
            k = int(rng_for(cfg.seed, rec["site"], rec["route_id"], f"augment_{epoch}").integers(0, 8))
        yield load_sample(rec, cfg, with_rgb=with_rgb, symmetry=k, site_cache=cache)


# ------------------------------------------------------------------------------- checks

def check_dataset(index: list[dict], cfg) -> dict:
    cell = cfg.grid.cell_size_m
    frac = cfg.expert.valid_sample_frac
    margin = cfg.expert.smooth.cost_margin
    failures: list[dict] = []

    def fail(check, rec, detail):
        failures.append({"check": check, "site": rec["site"], "route_id": rec["route_id"],
                         "detail": detail})

    per_split: dict[str, int] = {}
    per_preset: dict[str, int] = {}
    split_of: dict[str, set] = {}
    by_site: dict[str, list] = {}
    for rec in index:
        per_split[rec["split"]] = per_split.get(rec["split"], 0) + 1
        split_of.setdefault(rec["site"], set()).add(rec["split"])
        by_site.setdefault(rec["site"], []).append(rec)
        for p in rec["presets"]:
            per_preset[p] = per_preset.get(p, 0) + 1
    for site, splits in sorted(split_of.items()):
        if len(splits) > 1:
            failures.append({"check": "site_in_multiple_splits", "site": site, "route_id": None,
                             "detail": sorted(splits)})
    for site, recs in by_site.items():
        folder = _site_folder(cfg, site)
        infl = np.load(folder / "blocked_inflated.npy", mmap_mode="r")
        queries = {q["query_id"]: q for q in _read_jsonl(folder / QUERIES_NAME)}
        routes: dict[tuple, dict] = {}
        for rnd in sorted({r["round"] for r in recs}):
            for r in _read_jsonl(folder / f"round_{rnd}" / ROUTES_NAME):
                routes[(rnd, r["route_id"])] = r
        for rec in recs:
            wp = np.asarray(rec["waypoints_uv"], dtype=np.float64).reshape(-1, 2)
            if wp.size == 0 or not np.all(np.abs(wp) <= 1.0):
                fail("waypoint_outside_tile", rec, "waypoint outside [-1, 1]")
            route = routes.get((rec["round"], rec["route_id"]))
            q = queries.get(rec["query_id"])
            if route is None or q is None:
                fail("missing_record", rec, "route or query not found in the site files")
                continue
            t0 = np.array([rec["col0"] * cell, rec["row0"] * cell])
            poly = np.asarray(route["polyline_xy"], dtype=np.float64).reshape(-1, 2)
            ends_ok = (len(poly) >= 2 and len(wp) >= 2
                       and np.allclose(poly[0], q["start_xy"], atol=_ENDS_TOL_M, rtol=0)
                       and np.allclose(poly[-1], q["goal_xy"], atol=_ENDS_TOL_M, rtol=0)
                       and np.allclose(wp[0], rec["start_uv"], atol=_ENDS_TOL_UV, rtol=0)
                       and np.allclose(wp[-1], rec["goal_uv"], atol=_ENDS_TOL_UV, rtol=0))
            if not ends_ok:
                fail("ends_mismatch", rec, "route ends differ from the query start/goal")
            if route["smooth_cost"] > (1 + margin) * route["raw_cost"] * (1 + 1e-9):
                fail("smooth_cost_over_margin", rec,
                     f"smooth {route['smooth_cost']} > (1+{margin}) * raw {route['raw_cost']}")
            if rec["train"] and len(poly) >= 2:
                s = rec["size"]
                cost = np.ones((s, s), np.float32)
                cost[np.asarray(infl[rec["row0"]:rec["row0"] + s, rec["col0"]:rec["col0"] + s])] = np.inf
                cost[rasterise_keepout(rec["keepout"], (s, s))] = np.inf
                if not is_clear(cost, poly - t0, cell, frac):
                    fail("route_crosses_blocked", rec,
                         "polyline hits an inflated-blocked or keep-out cell")
    n_train = sum(1 for r in index if r["train"])
    return {
        "ok": not failures,
        "n_records": len(index),
        "n_train": n_train,
        "n_baseline": len(index) - n_train,
        "samples_per_split": dict(sorted(per_split.items())),
        "routes_per_preset": dict(sorted(per_preset.items())),
        "n_failures": len(failures),
        "failures": failures,
    }


# -------------------------------------------------------------------------------- runner

def _sha16_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def run_dataset(round: int, cfg, force: bool = False) -> dict:
    """Build + check the index for ``round``; write ``index.jsonl`` and ``report.json``."""
    rnd = int(round)
    split = {"train": list(cfg.dataset.split.train), "val": list(cfg.dataset.split.val),
             "test": list(cfg.dataset.split.test)}
    sites = sorted({s for names in split.values() for s in names})
    out = Path(cfg.paths.data_dir) / "dataset" / f"round_{rnd}"
    ipath, rpath = out / INDEX_NAME, out / REPORT_NAME
    digest = config_hash(cfg, DATASET_PREFIXES)
    hashes = {}
    for s in sites:
        p = _site_folder(cfg, s) / f"round_{rnd}" / ROUTES_NAME
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found: run the expert for round {rnd} first")
        hashes[s] = _sha16_file(p)
    if not force and ipath.is_file() and rpath.is_file():
        try:
            old = json.loads(rpath.read_text(encoding="utf-8"))
            if old.get("ok") and old.get("config_hash") == digest and old.get("routes_sha256") == hashes:
                return old
        except (OSError, ValueError):
            pass
    index = build_index(split, rnd, cfg)
    report = check_dataset(index, cfg)
    report.update({"round": rnd, "config_hash": digest, "routes_sha256": hashes,
                   "split_sites": split})
    out.mkdir(parents=True, exist_ok=True)
    _atomic_text(ipath, "".join(json.dumps(r, sort_keys=True) + "\n" for r in index))
    _atomic_text(rpath, json.dumps(report, sort_keys=True, indent=2) + "\n")
    if not report["ok"]:
        first = "; ".join(f"{f['check']} ({f['site']}, {f['route_id']})" for f in report["failures"][:5])
        raise ValueError(f"dataset check failed with {report['n_failures']} failure(s): {first}")
    return report
