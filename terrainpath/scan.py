"""Find map-sized windows of a large site that are worth looking at.

    uv run python -m terrainpath.scan SITE --override configs/kart_tenth.yaml

The whole site (or ``site.crop_m`` of it) is classified with the kart's rules (terrain.py) in
tiles, several at once, each with a margin so its cells come out as they would from one pass over
the site. Then every window of ``scan.window_cells`` at steps of ``scan.stride_cells`` is measured:

free share       where the kart's centre fits
obstacle share   cells labelled step, slope or raised
relief, hill     the window's height range, and the same once its overall tilt (the best-fitting
                 plane) is taken off: how much hill and valley it holds
connected share  how much of the free ground is one region
patch share      the largest single patch of obstacle cells, as a share of the window
detour           for random start and goal pairs in that region, at least
                 ``scan.min_separation_frac`` of the window apart: the shortest route through free
                 ground over the straight distance, both on the 8-neighbour grid, so a clear
                 straight route is exactly 1. Kept as the median and the 90th percentile over the
                 pairs, and as the share of pairs whose route bends (is longer than
                 ``scan.bend_detour``). ``scan.n_pairs`` pairs from ``scan.n_sources`` random starts,
                 one route search per start

Two kinds of window pass. Both have no more unknown ground than ``scan.max_unknown_share`` and at
least ``scan.min_connected_share`` of their free ground in one region.

obstacle map  free share between ``scan.free_share_min`` and ``scan.free_share_max``, obstacle share
              over ``scan.open_obstacle_max``, no patch over ``scan.max_patch_share`` and a 90th
              percentile detour of at most ``scan.max_detour_p90``: things to drive round, but no
              solid block covering much of the map and no wall or ditch that cuts it, even one
              with a gap (the median misses a band off to one side, where few pairs cross it)
open map      obstacle share of at most ``scan.open_obstacle_max`` and a hill of at least
              ``scan.open_min_hill_m``: almost all traversable, so routes are shaped by the ground's
              height alone (valley or over the hill)

Up to ``scan.top_k`` obstacle maps are picked by bending share, most first, then up to
``scan.open_top_k`` open maps by hill, most first; none overlaps a window picked before it. Each
picked window is then built as its own site crop by the ordinary runner (align, terrain, view3d),
so a candidate's files are exactly what a site of that crop would get. A candidate is named after
its window's top-left cell, ``<site>_r<row>_c<col>``, so a window keeps its name when the limits
change.

Writes under ``<paths.data_dir>/scan/<site>/``: ``label.npy`` and ``free.npy`` (the whole scan
area), ``ground_small.npy`` (every ``scan.preview_stride``-th cell), ``scan.json`` (every window's
measures and the picks), ``scan_overview.png``; and ``<paths.data_dir>/candidates/<name>/``.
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
from skimage.graph import MCP_Geometric

from terrainpath import terrain as T
from terrainpath.align import _origin, _shape_for, resample_height, validity_mask
from terrainpath.config import config_from_dict, config_hash, config_to_dict, rng_for
from terrainpath.site import load_raw_site

SCAN_PREFIXES = ("site", "scale", "grid", "validity", "terrain", "scan.tile_cells", "scan.preview_stride")
# Settings a window's region and route measures depend on, besides the labels: changing only the
# limits or the counts picked reuses the measures saved in scan.json.
MEASURE_PREFIXES = ("seed", "scan.window_cells", "scan.stride_cells", "scan.n_pairs", "scan.n_sources",
                    "scan.min_separation_frac", "scan.bend_detour")
MEASURED = ("connected_share", "patch_share", "detour_median", "detour_p90", "bend_share", "pairs")
MARGIN_CELLS_EXTRA = 6     # cells beyond the rules' reach kept round a tile
EIGHT = np.ones((3, 3), bool)
DIAG_EXTRA = math.sqrt(2.0) - 1.0
PICK_COLOURS = {"obstacles": "#22d3ee", "open": "#e879f9"}

_RAW = None                # the worker's site (heights only)
_WIN = None                # the worker's (free, label) of the scan area, memory-mapped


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


def largest_region(mask: np.ndarray) -> tuple[np.ndarray, float]:
    """The largest 8-connected region of ``mask`` and its share of the True cells (0 if none)."""
    mask = np.asarray(mask, bool)
    lab, n = ndimage.label(mask, structure=EIGHT)
    if not n:
        return np.zeros_like(mask), 0.0
    sizes = np.bincount(lab.ravel())[1:]
    return lab == int(sizes.argmax()) + 1, float(sizes.max() / sizes.sum())


def largest_patch_share(blocked: np.ndarray) -> float:
    """The largest 8-connected patch of ``blocked`` cells, as a share of all cells."""
    blocked = np.asarray(blocked, bool)
    lab, n = ndimage.label(blocked, structure=EIGHT)
    return float(np.bincount(lab.ravel())[1:].max() / blocked.size) if n else 0.0


def hill_m(ground: np.ndarray) -> float:
    """Height range of ``ground`` once the best-fitting plane is taken off (NaN cells ignored)."""
    g = np.asarray(ground, np.float64)
    ok = np.isfinite(g)
    if ok.sum() < 3:
        return 0.0
    y, x = np.nonzero(ok)
    a = np.c_[x, y, np.ones(len(x))]
    coef, *_ = np.linalg.lstsq(a, g[ok], rcond=None)
    res = g[ok] - a @ coef
    return float(res.max() - res.min())


def route_detours(region: np.ndarray, n_pairs: int, n_sources: int, min_sep_frac: float, rng) -> np.ndarray:
    """Detours of up to ``n_pairs`` random far-apart pairs in the connected ``region`` (module text):
    ``n_sources`` random starts, one route search each, and random goals at least ``min_sep_frac`` of
    the side away. Shortest 8-neighbour route inside the region over the 8-neighbour straight distance;
    ``inf`` if a goal cannot be reached. Empty if the region is empty or no goal is far enough."""
    region = np.asarray(region, bool)
    cells = np.argwhere(region)
    if not len(cells):
        return np.zeros(0)
    cost = np.where(region, 1.0, -1.0)
    reach = min_sep_frac * max(region.shape)
    out = []
    for k, a in enumerate(cells[rng.integers(0, len(cells), n_sources)]):
        want = n_pairs // n_sources + (k < n_pairs % n_sources)
        t = cells[rng.integers(0, len(cells), 8 * want)]
        d = np.abs(t - a)
        far = np.hypot(d[:, 0], d[:, 1]) >= reach
        t, d = t[far][:want], d[far][:want]
        if not len(t):
            continue
        cum, _ = MCP_Geometric(cost, fully_connected=True).find_costs([tuple(int(v) for v in a)])
        route = cum[t[:, 0], t[:, 1]]
        out.append(np.where(np.isfinite(route), route, np.inf) / (d.max(axis=1) + DIAG_EXTRA * d.min(axis=1)))
    return np.concatenate(out) if out else np.zeros(0)


def window_measures(free: np.ndarray, label: np.ndarray, sc, rng, routes: bool = True) -> dict:
    """Connected share and patch share of one window; with ``routes``, also its detour median and 90th
    percentile, bending share and the number of pairs used (module text)."""
    region, conn = largest_region(free)
    out = {"connected_share": conn, "patch_share": largest_patch_share(T.blocked(label))}
    if routes:
        r = route_detours(region, sc.n_pairs, sc.n_sources, sc.min_separation_frac, rng)
        q = np.quantile(r, [0.5, 0.9]) if len(r) else (0.0, 0.0)
        out.update(detour_median=float(q[0]), detour_p90=float(q[1]),
                   bend_share=float(np.mean(r > sc.bend_detour)) if len(r) else 0.0, pairs=int(len(r)))
    return out


def window_kind(w: dict, sc) -> str | None:
    """``"open"``, ``"obstacles"`` or None, from a window's shares and hill alone."""
    if w["unknown_share"] > sc.max_unknown_share:
        return None
    if w["obstacle_share"] <= sc.open_obstacle_max:
        return "open" if w["hill_m"] >= sc.open_min_hill_m else None
    return "obstacles" if sc.free_share_min <= w["free_share"] <= sc.free_share_max else None


def window_passes(w: dict, sc) -> bool:
    """Whether a measured window of a kind passes that kind's limits (module text)."""
    if w.get("kind") is None or w["connected_share"] < sc.min_connected_share:
        return False
    if w["kind"] == "open":
        return True
    return (w["patch_share"] <= sc.max_patch_share and w["pairs"] > 0
            and w["detour_p90"] <= sc.max_detour_p90)


def _init_measure(folder):
    global _WIN
    _WIN = (np.load(Path(folder) / "free.npy", mmap_mode="r"), np.load(Path(folder) / "label.npy", mmap_mode="r"))


def _measure_job(job):
    r, c, size, routes, sc, rng = job
    free, label = _WIN
    return window_measures(np.asarray(free[r:r + size, c:c + size]), np.asarray(label[r:r + size, c:c + size]),
                           sc, rng, routes)


def measure_windows(folder: Path, site: str, cfg, log=print, reuse: dict | None = None) -> list[dict]:
    """Every window's measures, in row-major order of its top-left cell. ``reuse`` maps a window's
    (row, col) to measures from an earlier run with the same labels and ``MEASURE_PREFIXES``; a
    window found there with the measures it needs is not measured again."""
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
    del label, free
    reuse = reuse or {}
    out, jobs = [], []
    n_reused = 0
    for i in range(n_free.shape[0]):
        for j in range(n_free.shape[1]):
            r, c = i * stride, j * stride
            w = {"row": r, "col": c, "free_share": n_free[i, j] / area, "unknown_share": n_unknown[i, j] / area,
                 "obstacle_share": n_obst[i, j] / area}
            g = small[r // ps:(r + size) // ps, c // ps:(c + size) // ps]
            w["relief_m"] = float(np.nanmax(g) - np.nanmin(g)) if np.isfinite(g).any() else 0.0
            w["hill_m"] = hill_m(g)
            w["kind"] = window_kind(w, sc)
            if w["kind"] is not None:
                routes = w["kind"] == "obstacles"
                old = reuse.get((r, c), {})
                if "connected_share" in old and (not routes or "detour_p90" in old):
                    w.update(old)
                    n_reused += 1
                else:
                    jobs.append((len(out), (r, c, size, routes, sc, rng_for(cfg.seed, site, f"win_{r}_{c}", "scan"))))
            out.append(w)
    workers = min(sc.workers, len(jobs))
    if workers <= 1:
        _init_measure(folder)
        results = [_measure_job(job) for _, job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_measure, initargs=(str(folder),)) as pool:
            results = list(pool.map(_measure_job, [job for _, job in jobs], chunksize=4))
    for (n, _), res in zip(jobs, results):
        out[n].update(res)
    for n, w in enumerate(out):
        w["passes"] = window_passes(w, sc)
        out[n] = {k2: (float(v) if isinstance(v, (np.floating, float)) else v) for k2, v in w.items()}
    n_ob = sum(w["passes"] and w["kind"] == "obstacles" for w in out)
    n_op = sum(w["passes"] and w["kind"] == "open" for w in out)
    log(f"[scan] {len(out)} windows of {size} cells at stride {stride}: {len(jobs)} measured, {n_reused} reused, "
        f"{n_ob} obstacle maps and {n_op} open maps pass")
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


def pick_windows(windows: list[dict], size: int, top_k: int, open_top_k: int = 0) -> list[dict]:
    """Passing obstacle maps by bending share, most first, up to ``top_k``; then passing open maps by
    hill, most first, up to ``open_top_k``. None overlaps a window picked before it."""
    picked = []

    def take(cands, n):
        got = 0
        for w in cands:
            if got == n:
                break
            if all(abs(w["row"] - p["row"]) >= size or abs(w["col"] - p["col"]) >= size for p in picked):
                picked.append(w)
                got += 1

    passing = [w for w in windows if w["passes"]]
    take(sorted((w for w in passing if w["kind"] == "obstacles"),
                key=lambda w: (-w["bend_share"], w["row"], w["col"])), top_k)
    take(sorted((w for w in passing if w["kind"] == "open"), key=lambda w: (-w["hill_m"], w["row"], w["col"])),
         open_top_k)
    return picked


def candidate_name(site: str, w: dict) -> str:
    """A candidate's folder name: the site and its window's top-left cell."""
    return f"{site}_r{w['row']:04d}_c{w['col']:04d}"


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
        ec = PICK_COLOURS[w["kind"]]
        ax.add_patch(Rectangle((w["col"] * cell, w["row"] * cell), size * cell, size * cell,
                               fill=False, ec="#111111", lw=2.6))
        ax.add_patch(Rectangle((w["col"] * cell, w["row"] * cell), size * cell, size * cell,
                               fill=False, ec=ec, lw=1.4))
        ax.text((w["col"] + 0.06 * size) * cell, (w["row"] + 0.06 * size) * cell, str(n), color="#111111",
                fontsize=12, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.2", fc=ec, ec="#111111", lw=0.8))
    ax.set_xlabel("east, m (kart scale)")
    ax.set_ylabel("south, m (kart scale)")
    ax.set_title(title, fontsize=11)
    shown = [c for c in (T.TRAVERSABLE, T.STEP, T.SLOPE, T.UNKNOWN) if np.any(lab == c)]
    ax.legend(handles=[Patch(color=np.asarray(LABEL_RGB[c]) / 255.0, label=T.LABEL_NAMES[c]) for c in shown]
              + [Patch(fc="none", ec=PICK_COLOURS["obstacles"], lw=1.4, label="picked: obstacle map"),
                 Patch(fc="none", ec=PICK_COLOURS["open"], lw=1.4, label="picked: open map"),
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
    m_digest = config_hash(cfg, SCAN_PREFIXES + MEASURE_PREFIXES)
    meta_path = folder / "scan.json"
    have = meta_path.is_file() and all((folder / n).is_file() for n in ("label.npy", "free.npy", "ground_small.npy"))
    old = json.loads(meta_path.read_text(encoding="utf-8")) if have else {}
    reuse = None
    if force or not have or old.get("classify_hash") != digest:
        rows, cols = classify_site(raw, cfg, folder, log)
    else:
        rows, cols = np.load(folder / "label.npy", mmap_mode="r").shape
        log("[scan] labels up to date")
        if old.get("measure_hash") == m_digest:
            reuse = {(w["row"], w["col"]): {k: w[k] for k in MEASURED if k in w} for w in old["windows"]}
    windows = measure_windows(folder, site_name, cfg, log, reuse)
    picked = pick_windows(windows, cfg.scan.window_cells, cfg.scan.top_k, cfg.scan.open_top_k)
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
        w["candidate"] = candidate_name(site_name, w)
        w["pick"] = i
        if candidates:
            ccfg = config_from_dict(config_to_dict(cfg), {
                "paths": {"data_dir": str(Path(cfg.paths.data_dir) / "candidates" / w["candidate"])},
                "site": {"crop_m": w["crop_m"]}})
            run(site_name, ccfg, stages=["terrain"], force=force, log=lambda *_: None)
            cfolder = Path(ccfg.paths.data_dir) / site_name
            run_view3d(cfolder, f"{site_name} candidate {i} ({w['kind']})", ccfg)
            out_c.append(str(cfolder))
            routes = (f"detour median {w['detour_median']:.2f} and 90th percentile {w['detour_p90']:.2f}, "
                      f"routes bending {w['bend_share']:.0%}, "
                      if w["kind"] == "obstacles" else "")
            log(f"[scan] candidate {i}, {w['kind']}: free {w['free_share']:.0%}, obstacles {w['obstacle_share']:.0%}, "
                f"largest patch {w['patch_share']:.0%}, {routes}hill {w['hill_m']:.1f} m -> {cfolder}")
    meta = {"stage": "scan", "classify_hash": digest, "measure_hash": m_digest, "site": site_name, "grid_shape": [rows, cols],
            "cell_size_m": cell, "scale_xy": cfg.scale.xy, "scale_z": cfg.scale.z, "origin_m": list(origin),
            "label_share": shares, "config": config_to_dict(cfg)["scan"], "picked": picked, "windows": windows}
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta, sort_keys=True, indent=1) + "\n")
    return {"windows": windows, "picked": picked, "folder": str(folder), "candidates": out_c,
            "label_share": shares, "grid_shape": (rows, cols)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m terrainpath.scan", description=__doc__.split("\n\n")[0])
    p.add_argument("sites", nargs="*", help="site names (see --all)")
    p.add_argument("--all", action="store_true", help="every site already scanned under <data_dir>/scan/")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--override", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-candidates", action="store_true", help="rank the windows only")
    p.add_argument("--gallery", action="store_true", help="write the gallery page afterwards")
    args = p.parse_args(argv)
    from terrainpath.config import load_config

    cfg = load_config(args.config, args.override)
    sites = list(args.sites)
    if args.all:
        sites += sorted(d.parent.name for d in (Path(cfg.paths.data_dir) / "scan").glob("*/scan.json")
                        if d.parent.name not in sites)
    if not sites:
        p.error("name at least one site, or --all")
    for site in sites:
        res = run_scan(site, cfg, args.force, not args.no_candidates)
        ls = res["label_share"]
        kinds = [w["kind"] for w in res["picked"]]
        print(f"{site}: traversable {ls['traversable']:.1%}, step {ls['step']:.1%}, slope {ls['slope']:.1%}, "
              f"unknown {ls['unknown']:.1%}; picked {kinds.count('obstacles')} obstacle and "
              f"{kinds.count('open')} open maps -> {res['folder']}", flush=True)
    if args.gallery:
        from terrainpath.gallery import write_gallery

        print(f"gallery: {write_gallery(cfg.paths.data_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
