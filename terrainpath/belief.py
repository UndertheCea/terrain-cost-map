"""The store of VLM danger scores and the per-patch risk cost built from it.

Patches are square blocks of ``belief.patch_cells`` grid cells; a patch id is
``(pr, pc)``, its row and column in the coarse patch grid (partial patches at
the right and bottom edges).  Scores live in an append-only JSON-lines file.
No model call happens here.  Site frame: ``(x, y)`` metres, x along columns,
y along rows, cell centres at ``(col + 0.5) * cell``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .config import Config, rng_for

__all__ = [
    "patch_grid_shape", "cell_to_patch", "patch_cells", "append_scores", "load_belief",
    "bayesian_bootstrap_means", "upper_cvar", "patch_risk", "belief_to_grids",
    "patches_on_paths", "belief_summary",
]


# ------------------------------------------------------------------ patch geometry

def patch_grid_shape(grid_shape, patch_size: int) -> tuple[int, int]:
    """Patch grid (rows, cols): ceil division, so edge patches may be partial."""
    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    return -(-rows // patch_size), -(-cols // patch_size)


def cell_to_patch(row: int, col: int, patch_size: int) -> tuple[int, int]:
    """Patch id containing grid cell ``(row, col)``."""
    return int(row) // patch_size, int(col) // patch_size


def patch_cells(pr: int, pc: int, patch_size: int, grid_shape) -> tuple[int, int, int, int]:
    """Half-open cell window ``(row0, row1, col0, col1)`` of a patch, clipped to the grid."""
    row0, col0 = pr * patch_size, pc * patch_size
    return (row0, min(row0 + patch_size, int(grid_shape[0])),
            col0, min(col0 + patch_size, int(grid_shape[1])))


# ------------------------------------------------------------------ file store

def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _validate_record(rec, prows: int, pcols: int) -> dict:
    if not isinstance(rec, dict):
        raise ValueError(f"record must be a dict, got {type(rec).__name__}")
    for key in ("patch", "score", "round"):
        if key not in rec:
            raise ValueError(f"record missing {key!r}: {rec!r}")
    patch = rec["patch"]
    if not isinstance(patch, (list, tuple)) or len(patch) != 2 or not all(_is_int(v) for v in patch):
        raise ValueError(f"patch id must be two ints: {patch!r}")
    pr, pc = int(patch[0]), int(patch[1])
    if not (0 <= pr < prows and 0 <= pc < pcols):
        raise ValueError(f"unknown patch id {(pr, pc)}; patch grid is {prows}x{pcols}")
    score = rec["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float, np.integer, np.floating)):
        raise ValueError(f"score must be a number: {score!r}")
    score = float(score)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"score must be finite and in [0, 1]: {score!r}")
    rnd = rec["round"]
    if not _is_int(rnd) or rnd < 0:
        raise ValueError(f"round must be a non-negative int: {rnd!r}")
    prov = rec.get("provenance", {})
    if not isinstance(prov, dict):
        raise ValueError(f"provenance must be a dict: {prov!r}")
    return {"patch": [pr, pc], "score": score, "round": int(rnd), "provenance": prov}


def append_scores(belief_path, records, grid_shape, patch_size: int) -> None:
    """Validate every record, then append them as JSON lines.

    Any bad record raises ValueError and nothing is written.  Earlier lines are
    never rewritten (the file is opened in append mode).
    """
    prows, pcols = patch_grid_shape(grid_shape, patch_size)
    clean = [_validate_record(r, prows, pcols) for r in records]
    # serialise before touching the file so a non-JSON provenance also rejects the batch
    try:
        lines = [json.dumps(r, sort_keys=True) + "\n" for r in clean]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"record not JSON-serialisable: {exc}") from exc
    if not lines:
        return
    path = Path(belief_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(lines))


def load_belief(belief_path, last_round: int | None = None) -> dict[tuple[int, int], list[float]]:
    """Per-patch score lists in file order; records after ``last_round`` are ignored."""
    path = Path(belief_path)
    out: dict[tuple[int, int], list[float]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if last_round is not None and rec["round"] > last_round:
                continue
            out.setdefault((int(rec["patch"][0]), int(rec["patch"][1])), []).append(float(rec["score"]))
    return out


# ------------------------------------------------------------------ statistics

def bayesian_bootstrap_means(scores, n_draws: int, rng, prior_score=None,
                             prior_weight: float = 0.0) -> np.ndarray:
    """Weighted means under Dirichlet weights (Bayesian bootstrap), shape ``[n_draws]``.

    Concentration 1 per real score, plus one pseudo-score ``prior_score`` with
    concentration ``prior_weight`` when ``prior_weight > 0`` (ASSUMPTIONS A6).
    """
    values = [float(s) for s in np.asarray(scores, dtype=float).ravel()]
    conc = [1.0] * len(values)
    if prior_weight > 0 and prior_score is not None:
        values.append(float(prior_score))
        conc.append(float(prior_weight))
    if not values:
        raise ValueError("no scores and no prior")
    vals = np.asarray(values)
    if len(values) == 1 or np.all(vals == vals[0]):
        return np.full(int(n_draws), vals[0])
    w = rng.dirichlet(np.asarray(conc), size=int(n_draws))
    return w @ vals


def upper_cvar(draws, alpha: float) -> float:
    """Mean of the upper tail of ``draws``: the top ``ceil((1 - alpha) * n)`` values.

    Taking a count k(alpha) (non-increasing in alpha) of the sorted draws and
    averaging the k largest is monotone non-decreasing in alpha by construction:
    the mean of the top k never decreases as k shrinks.  This avoids the
    quantile-threshold formulation, whose tie and interpolation behaviour can
    break monotonicity.  alpha 0 uses all draws, i.e. ``draws.mean()`` exactly.
    """
    d = np.asarray(draws, dtype=float).ravel()
    n = d.size
    k = min(max(int(math.ceil((1.0 - float(alpha)) * n)), 1), n)
    if k == n:
        return float(d.mean())
    return float(np.sort(d)[n - k:].mean())


def patch_risk(scores, cfg: Config, rng) -> tuple[float, float, float, int]:
    """``(mean, cost, spread, count)`` of one patch.

    mean includes the prior pseudo-score; cost is the upper CVaR of the
    bootstrap draws at ``cfg.belief.alpha``; spread is their std (A8).
    An unscored patch returns ``(prior, prior, 0.0, 0)`` without drawing.
    """
    b = cfg.belief
    scores = np.asarray(list(scores), dtype=float)
    n = int(scores.size)
    if n == 0:
        return float(b.prior_score), float(b.prior_score), 0.0, 0
    mean = (float(scores.sum()) + b.prior_weight * b.prior_score) / (n + b.prior_weight)
    draws = bayesian_bootstrap_means(scores, b.n_resamples, rng, b.prior_score, b.prior_weight)
    return float(mean), upper_cvar(draws, b.alpha), float(draws.std()), n


def belief_to_grids(belief, grid_shape, cfg: Config, site_name: str):
    """Paint per-patch risk onto the grid: ``(cost f32, uncertainty f32, count i32)``.

    Each scored patch uses its own generator (A7).  Patch ids outside the grid
    are ignored.  With ``belief.soft_edge_cells > 0`` the cost is Gaussian
    blurred (``mode="nearest"``) and clipped to [0, 1] (A9).
    """
    shape = (int(grid_shape[0]), int(grid_shape[1]))
    size = cfg.belief.patch_cells
    prows, pcols = patch_grid_shape(shape, size)
    cost = np.full(shape, cfg.belief.prior_score, dtype=np.float32)
    unc = np.zeros(shape, dtype=np.float32)
    cnt = np.zeros(shape, dtype=np.int32)
    for (pr, pc), scores in belief.items():
        if not (0 <= pr < prows and 0 <= pc < pcols) or len(scores) == 0:
            continue
        rng = rng_for(cfg.seed, site_name, f"patch_{pr}_{pc}", "belief")
        _, c, s, n = patch_risk(scores, cfg, rng)
        r0, r1, c0, c1 = patch_cells(pr, pc, size, shape)
        cost[r0:r1, c0:c1] = c
        unc[r0:r1, c0:c1] = s
        cnt[r0:r1, c0:c1] = n
    if cfg.belief.soft_edge_cells > 0:
        cost = np.clip(gaussian_filter(cost, sigma=cfg.belief.soft_edge_cells, mode="nearest"),
                       0.0, 1.0).astype(np.float32)
    return cost, unc, cnt


# ------------------------------------------------------------------ paths

def _segment_patches(p0, p1, prows: int, pcols: int, out: set) -> None:
    """Add every patch the segment p0->p1 passes through (patch units: x=col, y=row).

    Exact: clip to the patch grid, collect the parameters where the segment
    crosses integer lines, and look up the patch of each sub-interval's midpoint.
    Patches are half-open ``[k, k+1)``; a sub-interval lying on a boundary line
    therefore belongs to the higher-index patch (clamped to the last patch on
    the far grid edge), and a segment that merely touches a patch at a corner
    is not counted for it.
    """
    x0, y0 = p0
    dx, dy = p1[0] - x0, p1[1] - y0
    t0, t1 = 0.0, 1.0
    for d, o, hi in ((dx, x0, pcols), (dy, y0, prows)):
        if d == 0.0:
            if o < 0.0 or o > hi:
                return
            continue
        ta, tb = (0.0 - o) / d, (hi - o) / d
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return
    ts = [t0, t1]
    for d, o in ((dx, x0), (dy, y0)):
        if d == 0.0:
            continue
        lo, hi = sorted((o + t0 * d, o + t1 * d))
        ks = np.arange(math.floor(lo) + 1, math.ceil(hi))
        ts.extend(((ks - o) / d).tolist())
    ts = np.unique(np.clip(np.asarray(ts), t0, t1))
    tm = (ts[:-1] + ts[1:]) / 2.0 if ts.size > 1 else ts
    cols = np.clip(np.floor(x0 + tm * dx).astype(int), 0, pcols - 1)
    rows = np.clip(np.floor(y0 + tm * dy).astype(int), 0, prows - 1)
    out.update(zip(rows.tolist(), cols.tolist()))


def patches_on_paths(polylines, grid_shape, cfg: Config) -> dict[tuple[int, int], int]:
    """Number of polylines crossing each patch (each counted at most once per patch).

    Polylines are ``[n, 2]`` arrays of ``(x, y)`` scaled metres in the site
    frame.  Boundary rule: patches are half-open, so a path running exactly
    along a patch boundary is assigned to the patch on the higher-index side
    (south / east); parts outside the grid are ignored.
    """
    size = cfg.belief.patch_cells
    prows, pcols = patch_grid_shape(grid_shape, size)
    side = size * cfg.grid.cell_size_m
    counts: dict[tuple[int, int], int] = {}
    for line in polylines:
        pts = np.asarray(line, dtype=float).reshape(-1, 2) / side
        if len(pts) == 0:
            continue
        hit: set = set()
        segs = zip(pts[:-1], pts[1:]) if len(pts) > 1 else [(pts[0], pts[0])]
        for a, b in segs:
            _segment_patches((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), prows, pcols, hit)
        for key in hit:
            counts[key] = counts.get(key, 0) + 1
    return counts


# ------------------------------------------------------------------ summary

def belief_summary(belief, grid_shape=None, patch_size: int | None = None) -> dict:
    """JSON-able summary: patches scored, scores per patch, mean within-patch spread."""
    lens = [len(v) for v in belief.values() if len(v) > 0]
    out: dict = {
        "n_patches_scored": len(lens),
        "n_scores": int(sum(lens)),
        "scores_per_patch": {
            "mean": float(np.mean(lens)) if lens else 0.0,
            "min": int(min(lens)) if lens else 0,
            "max": int(max(lens)) if lens else 0,
        },
        "mean_spread": float(np.mean([np.std(v) for v in belief.values() if len(v) > 0])) if lens else 0.0,
    }
    if grid_shape is not None:
        if patch_size is None:
            raise ValueError("patch_size is required with grid_shape")
        prows, pcols = patch_grid_shape(grid_shape, patch_size)
        total = prows * pcols
        out["n_patches_total"] = int(total)
        out["share_scored"] = len(lens) / total if total else 0.0
    return out
