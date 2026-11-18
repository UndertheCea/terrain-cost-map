"""Find map-sized windows of a large site that are worth looking at.

    uv run python -m terrainpath.scan SITE --override configs/kart_tenth.yaml

The whole site (or ``site.crop_m`` of it) is classified with the kart's rules (terrain.py) in
tiles, several at once, each with a margin so its cells come out as they would from one pass over
the site. Then every window of ``scan.window_cells`` at steps of ``scan.stride_cells`` is measured:

free share       where the kart's centre fits
connected share  how much of that free ground is one region
blocked share    of random start and goal pairs in that region, at least
                 ``scan.min_separation_frac`` of the window apart, the share whose straight line
                 crosses ground the kart's centre cannot be on: how often a route has to go around
                 something

A window passes when it has no more unknown ground than ``scan.max_unknown_share``, its free share
lies between ``scan.free_share_min`` and ``scan.free_share_max``, and its connected share is at
least ``scan.min_connected_share``. The passing windows are picked greedily by blocked share, most
first, none overlapping one already picked, up to ``scan.top_k``. Each picked window is then built
as its own site crop by the ordinary runner (align, terrain, view3d), so a candidate's files are
exactly what a site of that crop would get.

Writes under ``<paths.data_dir>/scan/<site>/``: ``label.npy`` and ``free.npy`` (the whole scan
area), ``ground_small.npy`` (every ``scan.preview_stride``-th cell), ``scan.json`` (every window's
measures and the picks), ``scan_overview.png``; and ``<paths.data_dir>/candidates/<site>_<nn>/``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

from terrainpath import terrain as T
from terrainpath.align import _origin, _shape_for, resample_height, validity_mask
from terrainpath.config import config_from_dict, config_hash, config_to_dict, rng_for
from terrainpath.site import load_raw_site

SCAN_PREFIXES = ("site", "scale", "grid", "validity", "terrain", "scan.tile_cells", "scan.preview_stride")
MARGIN_CELLS_EXTRA = 6     # cells beyond the rules' reach kept round a tile
LINE_SAMPLES_PER_CELL = 1.0

_RAW = None                # the worker's site (heights only)


# ------------------------------------------------------------------ classifying in tiles

def tile_margin(cfg) -> int:
    """Cells a tile needs round it so its own cells match a pass over the whole site: the median's
    window, then the plane's on the median, the step rule's reach, and the robot's half width."""
    w = max(1, T.window_cells(cfg.terrain.ground_window_m, cfg.grid.cell_size_m))
    half = int(math.ceil(0.5 * cfg.terrain.robot_width_m / cfg.grid.cell_size_m)) + 1
    gap = int(math.ceil(cfg.terrain.robot_width_m / cfg.grid.cell_size_m)) + 1
    return max(2 * w + cfg.terrain.step_cells + half, gap) + MARGIN_CELLS_EXTRA


def _tile_cfg(cfg, origin, r0, r1, c0, c1):
    """The config whose crop is cells [r0, r1) x [c0, c1) of the scan area."""
    u = cfg.grid.cell_size_m / cfg.scale.xy              # unscaled metres per cell
    ox, oy = origin
    crop = [ox + c0 * u, oy + r0 * u, ox + c1 * u, oy + r1 * u]
    return config_from_dict(config_to_dict(cfg), {"site": {"crop_m": crop}})


def _init_worker(raw):
    global _RAW
    _RAW = raw


def _classify_tile(job):
    """One tile with its margin -> (r0, r1, c0, c1, label, free, ground) for the tile's own cells."""
    cfg, origin, (r0, r1, c0, c1), (a0, a1, b0, b1), valid = job
    tcfg = _tile_cfg(cfg, origin, a0, a1, b0, b1)
    shape = (a1 - a0, b1 - b0)
    got = _shape_for(_RAW, tcfg)
    if got != shape:
        raise RuntimeError(f"tile {r0, c0}: grid {got} is not the expected {shape}")
    height = resample_height(_RAW, shape, tcfg)
    tm = T.classify(height, valid, cfg.grid.cell_size_m, cfg.terrain)
    free = T.robot_free(tm, cfg.terrain.robot_width_m)
    own = (slice(r0 - a0, r1 - a0), slice(c0 - b0, c1 - b0))
    return r0, r1, c0, c1, tm.label[own], free[own], tm.ground[own]


def classify_site(raw, cfg, folder: Path, log=print) -> tuple[int, int]:
    """Classify the scan area tile by tile into ``label.npy``, ``free.npy`` and ``ground_small.npy``
    under ``folder``. Returns the area's (rows, cols)."""
    rows, cols = _shape_for(raw, cfg)
    origin = _origin(raw, cfg)
    valid = validity_mask(raw, (rows, cols), cfg)
    m, t, ps = tile_margin(cfg), cfg.scan.tile_cells, cfg.scan.preview_stride
    jobs = []
    for r0 in range(0, rows, t):
        for c0 in range(0, cols, t):
            r1, c1 = min(rows, r0 + t), min(cols, c0 + t)
            a0, a1, b0, b1 = max(0, r0 - m), min(rows, r1 + m), max(0, c0 - m), min(cols, c1 + m)
            jobs.append((cfg, origin, (r0, r1, c0, c1), (a0, a1, b0, b1), valid[a0:a1, b0:b1].copy()))
    folder.mkdir(parents=True, exist_ok=True)
    label = np.lib.format.open_memmap(folder / "label.npy", mode="w+", dtype=np.uint8, shape=(rows, cols))
    free = np.lib.format.open_memmap(folder / "free.npy", mode="w+", dtype=np.bool_, shape=(rows, cols))
    small = np.full((math.ceil(rows / ps), math.ceil(cols / ps)), np.nan, np.float32)

    def store(res):
        r0, r1, c0, c1, lab, fr, ground = res
        label[r0:r1, c0:c1] = lab
        free[r0:r1, c0:c1] = fr
        rs, cs = (-r0) % ps, (-c0) % ps                  # first cell of the tile on the preview's lattice
        small[(r0 + rs) // ps:(r0 + rs) // ps + len(range(rs, r1 - r0, ps)),
              (c0 + cs) // ps:(c0 + cs) // ps + len(range(cs, c1 - c0, ps))] = ground[rs::ps, cs::ps]

    slim = type(raw)(**{**raw.__dict__, "aerial": np.zeros((1, 1, 3), np.uint8)})   # workers need heights only
    workers = min(cfg.scan.workers, len(jobs))
    if workers <= 1:
        _init_worker(slim)
        for n, job in enumerate(jobs, 1):
            store(_classify_tile(job))
            log(f"[scan] tile {n}/{len(jobs)}")
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(slim,)) as pool:
            for n, res in enumerate(pool.map(_classify_tile, jobs), 1):
                store(res)
                log(f"[scan] tile {n}/{len(jobs)}")
    label.flush()
    free.flush()
    del label, free
    np.save(folder / "ground_small.npy", small)
    return rows, cols


# ------------------------------------------------------------------ measuring windows

def block_counts(mask, stride: int) -> np.ndarray:
    """Number of True cells in each whole ``stride`` x ``stride`` block of ``mask``."""
    rows, cols = mask.shape
    nr, nc = rows // stride, cols // stride
    out = np.zeros((nr, nc), np.int64)
    for i in range(nr):
        strip = np.asarray(mask[i * stride:(i + 1) * stride, :nc * stride])
        out[i] = strip.reshape(stride, nc, stride).sum(axis=(0, 2))
    return out


def window_sums(blocks: np.ndarray, k: int) -> np.ndarray:
    """Sum of every ``k`` x ``k`` run of blocks: entry (i, j) is the window starting at block (i, j)."""
    c = np.zeros((blocks.shape[0] + 1, blocks.shape[1] + 1), np.int64)
    c[1:, 1:] = blocks.cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def straight_blocked_share(free: np.ndarray, n_pairs: int, min_sep_frac: float, rng) -> tuple[float, float, int]:
    """(connected share, blocked share, pairs used) of one window's free mask (module text)."""
    free = np.asarray(free, bool)
    n_free = int(free.sum())
    if not n_free:
        return 0.0, 0.0, 0
    lab, k = ndimage.label(free, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())[1:]
    big = int(sizes.argmax()) + 1
    cells = np.argwhere(lab == big)
    side = max(free.shape)
    a = cells[rng.integers(0, len(cells), 8 * n_pairs)]
    b = cells[rng.integers(0, len(cells), 8 * n_pairs)]
    far = np.hypot(*(a - b).T) >= min_sep_frac * side
    a, b = a[far][:n_pairs], b[far][:n_pairs]
    if not len(a):
        return float(sizes.max() / n_free), 0.0, 0
    t = np.linspace(0.0, 1.0, int(math.ceil(side * math.sqrt(2) * LINE_SAMPLES_PER_CELL)) + 1)
    rr = np.rint(a[:, :1] + (b[:, :1] - a[:, :1]) * t).astype(np.int64)
    cc = np.rint(a[:, 1:] + (b[:, 1:] - a[:, 1:]) * t).astype(np.int64)
    blocked = ~free[rr, cc].all(axis=1)
    return float(sizes.max() / n_free), float(blocked.mean()), int(len(a))


def measure_windows(folder: Path, site: str, cfg, log=print) -> list[dict]:
    """Every window's measures, in row-major order of its top-left cell."""
    sc = cfg.scan
    label = np.load(folder / "label.npy", mmap_mode="r")
    free = np.load(folder / "free.npy", mmap_mode="r")
    small = np.load(folder / "ground_small.npy")
    size, stride, ps = sc.window_cells, sc.stride_cells, sc.preview_stride
    k = size // stride
    area = float(size * size)
    n_free = window_sums(block_counts(free, stride), k)
    n_unknown = window_sums(block_counts(_Eq(label, T.UNKNOWN), stride), k)
    n_obst = window_sums(block_counts(_Blocked(label), stride), k)
    out = []
    for i in range(n_free.shape[0]):
        for j in range(n_free.shape[1]):
            r, c = i * stride, j * stride
            w = {"row": r, "col": c, "free_share": n_free[i, j] / area, "unknown_share": n_unknown[i, j] / area,
                 "obstacle_share": n_obst[i, j] / area}
            g = small[r // ps:(r + size) // ps, c // ps:(c + size) // ps]
            w["relief_m"] = float(np.nanmax(g) - np.nanmin(g)) if np.isfinite(g).any() else 0.0
            ok = (w["unknown_share"] <= sc.max_unknown_share
                  and sc.free_share_min <= w["free_share"] <= sc.free_share_max)
            if ok:
                rng = rng_for(cfg.seed, site, f"win_{r}_{c}", "scan")
                conn, blocked, used = straight_blocked_share(np.asarray(free[r:r + size, c:c + size]),
                                                             sc.n_pairs, sc.min_separation_frac, rng)
                w.update(connected_share=conn, blocked_share=blocked, pairs=used)
                ok = conn >= sc.min_connected_share and used > 0
            w["passes"] = bool(ok)
            out.append({k2: (float(v) if isinstance(v, (np.floating, float)) else v) for k2, v in w.items()})
    log(f"[scan] {len(out)} windows of {size} cells at stride {stride}, {sum(w['passes'] for w in out)} pass")
    return out


class _Eq:
    """A lazy ``label == code`` that block_counts can slice strip by strip."""

    def __init__(self, label, code):
        self.label, self.code, self.shape = label, code, label.shape

    def __getitem__(self, key):
        return np.asarray(self.label[key]) == self.code


class _Blocked(_Eq):
    def __init__(self, label):
        super().__init__(label, None)

    def __getitem__(self, key):
        return T.blocked(np.asarray(self.label[key]))


def pick_windows(windows: list[dict], size: int, top_k: int) -> list[dict]:
    """The passing windows by blocked share, most first, none overlapping one already picked."""
    picked = []
    for w in sorted((w for w in windows if w["passes"]), key=lambda w: (-w["blocked_share"], w["row"], w["col"])):
        if all(abs(w["row"] - p["row"]) >= size or abs(w["col"] - p["col"]) >= size for p in picked):
            picked.append(w)
            if len(picked) == top_k:
                break
    return picked


def window_crop_m(w: dict, origin, cfg) -> list[float]:
    """A window's ``site.crop_m``: unscaled metres from the site's north-west corner."""
    u = cfg.grid.cell_size_m / cfg.scale.xy
    n = cfg.scan.window_cells
    return [origin[0] + w["col"] * u, origin[1] + w["row"] * u,
            origin[0] + (w["col"] + n) * u, origin[1] + (w["row"] + n) * u]


# ------------------------------------------------------------------ overview image

def save_overview(folder: Path, picked: list[dict], windows: list[dict], cfg, title: str) -> Path:
    """The whole scan area's labels over shaded relief, the passing windows faint and the picks numbered."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    from terrainpath.view3d import LABEL_RGB
    from terrainpath.viz import hillshade

    ps, size, cell = cfg.scan.preview_stride, cfg.scan.window_cells, cfg.grid.cell_size_m
    label = np.load(folder / "label.npy", mmap_mode="r")
    lab = np.asarray(label[::ps, ::ps])
    small = np.load(folder / "ground_small.npy")
    g = np.where(np.isfinite(small), small, np.nanmin(small) if np.isfinite(small).any() else 0.0)
    shade = hillshade(g, cell * ps, cfg.viz.hillshade_azimuth_deg, cfg.viz.hillshade_altitude_deg)
    img = np.zeros(lab.shape + (3,), np.float32)
    for code, rgb in LABEL_RGB.items():
        img[lab == code] = rgb
    img = np.clip(img / 255.0 * (0.45 + 0.75 * shade[..., None]), 0, 1)
    ext = (0, lab.shape[1] * ps * cell, lab.shape[0] * ps * cell, 0)
    h = 9.0 * lab.shape[0] / max(lab.shape)
    fig, ax = plt.subplots(figsize=(9.0 * lab.shape[1] / max(lab.shape) + 2.6, h + 0.8), dpi=120)
    ax.imshow(img, extent=ext, interpolation="nearest")
    for w in windows:
        if w["passes"]:
            ax.add_patch(Rectangle((w["col"] * cell, w["row"] * cell), size * cell, size * cell,
                                   fill=False, ec=(1, 1, 1, 0.22), lw=0.6))
    for n, w in enumerate(picked, 1):
        ax.add_patch(Rectangle((w["col"] * cell, w["row"] * cell), size * cell, size * cell,
                               fill=False, ec="#111111", lw=2.6))
        ax.add_patch(Rectangle((w["col"] * cell, w["row"] * cell), size * cell, size * cell,
                               fill=False, ec="#22d3ee", lw=1.4))
        ax.text((w["col"] + 0.06 * size) * cell, (w["row"] + 0.06 * size) * cell, str(n), color="#111111",
                fontsize=12, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.2", fc="#22d3ee", ec="#111111", lw=0.8))
    ax.set_xlabel("east, m (kart scale)")
    ax.set_ylabel("south, m (kart scale)")
    ax.set_title(title, fontsize=11)
    shown = [c for c in (T.TRAVERSABLE, T.STEP, T.SLOPE, T.UNKNOWN) if np.any(lab == c)]
    ax.legend(handles=[Patch(color=np.asarray(LABEL_RGB[c]) / 255.0, label=T.LABEL_NAMES[c]) for c in shown]
              + [Patch(fc="none", ec="#22d3ee", lw=1.4, label="picked window"),
                 Patch(fc="none", ec=(0.6, 0.6, 0.6), lw=0.6, label="passing window")],
              loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    fig.tight_layout()
    path = folder / "scan_overview.png"
    fig.savefig(path, format="png", metadata={"Software": None})
    plt.close(fig)
    return path


# ------------------------------------------------------------------ stage

def run_scan(site_name: str, cfg, force: bool = False, candidates: bool = True, log=print) -> dict:
    """Scan one site (module text). Returns ``{"windows", "picked", "folder", "candidates"}``."""
    from terrainpath.run_pipeline import run
    from terrainpath.view3d import run_view3d

    site_folder = Path(cfg.paths.sites_dir) / site_name
    folder = Path(cfg.paths.data_dir) / "scan" / site_name
    raw = load_raw_site(site_folder, cfg)
    origin = _origin(raw, cfg)
    digest = config_hash(cfg, SCAN_PREFIXES)
    meta_path = folder / "scan.json"
    have = meta_path.is_file() and all((folder / n).is_file() for n in ("label.npy", "free.npy", "ground_small.npy"))
    if force or not have or json.loads(meta_path.read_text(encoding="utf-8")).get("classify_hash") != digest:
        rows, cols = classify_site(raw, cfg, folder, log)
    else:
        rows, cols = np.load(folder / "label.npy", mmap_mode="r").shape
        log("[scan] labels up to date")
    windows = measure_windows(folder, site_name, cfg, log)
    picked = pick_windows(windows, cfg.scan.window_cells, cfg.scan.top_k)
    cell, size = cfg.grid.cell_size_m, cfg.scan.window_cells
    label = np.load(folder / "label.npy", mmap_mode="r")
    n = label.size
    shares = {name: float(np.count_nonzero(np.asarray(label) == code) / n) for code, name in enumerate(T.LABEL_NAMES)}
    del label
    title = (f"{site_name}: {cols * cell:.0f} m x {rows * cell:.0f} m at kart scale "
             f"({cfg.scale.xy:g} of real size), windows of {size * cell:.0f} m")
    save_overview(folder, picked, windows, cfg, title)
    out_c = []
    for i, w in enumerate(picked, 1):
        w["crop_m"] = window_crop_m(w, origin, cfg)
        w["candidate"] = f"{site_name}_{i:02d}"
        if candidates:
            ccfg = config_from_dict(config_to_dict(cfg), {
                "paths": {"data_dir": str(Path(cfg.paths.data_dir) / "candidates" / w["candidate"])},
                "site": {"crop_m": w["crop_m"]}})
            run(site_name, ccfg, stages=["terrain"], force=force, log=lambda *_: None)
            cfolder = Path(ccfg.paths.data_dir) / site_name
            run_view3d(cfolder, f"{site_name} candidate {i}", ccfg)
            out_c.append(str(cfolder))
            log(f"[scan] candidate {i}: free {w['free_share']:.0%}, connected {w['connected_share']:.0%}, "
                f"straight line blocked {w['blocked_share']:.0%}, relief {w['relief_m']:.1f} m -> {cfolder}")
    meta = {"stage": "scan", "classify_hash": digest, "site": site_name, "grid_shape": [rows, cols],
            "cell_size_m": cell, "scale_xy": cfg.scale.xy, "scale_z": cfg.scale.z, "origin_m": list(origin),
            "label_share": shares, "config": config_to_dict(cfg)["scan"], "picked": picked, "windows": windows}
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta, sort_keys=True, indent=1) + "\n")
    return {"windows": windows, "picked": picked, "folder": str(folder), "candidates": out_c,
            "label_share": shares, "grid_shape": (rows, cols)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m terrainpath.scan", description=__doc__.split("\n\n")[0])
    p.add_argument("site")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--override", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-candidates", action="store_true", help="rank the windows only")
    args = p.parse_args(argv)
    from terrainpath.config import load_config

    cfg = load_config(args.config, args.override)
    res = run_scan(args.site, cfg, args.force, not args.no_candidates)
    ls = res["label_share"]
    print(f"{args.site}: traversable {ls['traversable']:.1%}, step {ls['step']:.1%}, slope {ls['slope']:.1%}, "
          f"unknown {ls['unknown']:.1%}; {len(res['picked'])} windows picked -> {res['folder']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
