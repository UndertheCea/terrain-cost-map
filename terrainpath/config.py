"""Typed, immutable configuration: loading, validation, hashing, seeded RNG.

This is the only module in the package that reads YAML.  The dataclass field
defaults are the defaults; ``configs/default.yaml`` mirrors them (a test checks).
"""
from __future__ import annotations

import copy
import hashlib
import json
import zlib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

RESERVED_PRESET = "shortest"


@dataclass(frozen=True)
class PathsCfg:
    sites_dir: str = "sites"
    data_dir: str = "data"


@dataclass(frozen=True)
class SiteCfg:
    crop_m: tuple[float, float, float, float] | None = None
    max_image_pixels: int = 400000000
    gray_value: int = 128


@dataclass(frozen=True)
class ScaleCfg:
    xy: float = 0.25
    z: float = 0.25


@dataclass(frozen=True)
class GridCfg:
    cell_size_m: float = 0.2
    max_cells_per_side: int = 8192
    height_smooth_sigma_cells: float = 0


@dataclass(frozen=True)
class ValidityCfg:
    min_gray_region_px: int = 64


@dataclass(frozen=True)
class AlignCfg:
    chunk_rows: int = 512


@dataclass(frozen=True)
class KartCfg:
    width_m: float = 0.4
    length_m: float = 0.7
    max_slope_deg: float = 20
    max_step_m: float = 0.08
    inflate_radius_m: float = 0.4


@dataclass(frozen=True)
class TerrainCfg:
    """Limits and windows of the classified height map (terrainpath/terrain.py).

    Defaults are the lab navigation stack's: erl_ground_nav ``config/jackal.yaml`` (robot width,
    ``sensor.max_step``, ``sensor.max_slope``) and erl_gpu_maps (``ground_window``, ``STEP_CELLS``,
    ``max_distance``).
    """

    robot_width_m: float = 0.43
    max_step_m: float = 0.06
    max_slope_rad: float = 0.35
    ground_window_m: float = 0.333
    step_cells: int = 2
    field_cap_m: float = 2.5
    block_rows: int = 256


@dataclass(frozen=True)
class ScanCfg:
    """The search for map-sized windows of a large site (terrainpath/scan.py)."""

    window_cells: int = 640
    stride_cells: int = 160
    tile_cells: int = 1280
    workers: int = 3
    free_share_min: float = 0.7
    free_share_max: float = 1.0
    min_connected_share: float = 0.9
    max_unknown_share: float = 0.0
    max_patch_share: float = 0.15
    max_detour_p90: float = 1.6
    bend_detour: float = 1.1
    n_pairs: int = 320
    n_sources: int = 16
    min_separation_frac: float = 0.4
    top_k: int = 6
    open_obstacle_max: float = 0.02
    open_min_hill_m: float = 1.5
    open_top_k: int = 2
    preview_stride: int = 8


@dataclass(frozen=True)
class GeometryCfg:
    slope_power: float = 2


@dataclass(frozen=True)
class SemanticsCfg:
    provider: str = "belief"
    file_path: str | None = None


@dataclass(frozen=True)
class BeliefCfg:
    patch_cells: int = 16
    prior_score: float = 0.5
    prior_weight: float = 1
    n_resamples: int = 3000
    alpha: float = 0.1
    soft_edge_cells: float = 0


def _default_presets() -> tuple[tuple[str, tuple[float, float]], ...]:
    return (("cautious", (10.0, 10.0)), ("balanced", (4.0, 4.0)), ("direct", (1.0, 1.0)))


@dataclass(frozen=True)
class FusionCfg:
    """``presets`` is a tuple of (name, (w_g, w_s)); use ``preset(name)``."""

    presets: tuple[tuple[str, tuple[float, float]], ...] = field(default_factory=_default_presets)

    def preset_names(self) -> tuple[str, ...]:
        return tuple(n for n, _ in self.presets)

    def preset(self, name: str) -> tuple[float, float]:
        for n, w in self.presets:
            if n == name:
                return w
        raise KeyError(f"unknown fusion preset {name!r}")

    def as_dict(self) -> dict[str, tuple[float, float]]:
        """A fresh plain dict copy (mutating it does not affect the config)."""
        return dict(self.presets)


@dataclass(frozen=True)
class TilesCfg:
    size_cells: int = 512
    stride_cells: int = 256


@dataclass(frozen=True)
class KeepoutCfg:
    query_share: float = 0.3
    max_zones: int = 3
    size_m: tuple[float, float] = (2.0, 10.0)


@dataclass(frozen=True)
class SmoothCfg:
    shortcut_tol: float = 0.02
    cost_margin: float = 0.05
    strengths: tuple[float, ...] = (1.0, 0.25, 0.1, 0.04, 0.01)
    shortcut_lookahead: int = 40


@dataclass(frozen=True)
class ExpertCfg:
    queries_per_tile: int = 40
    candidate_factor: float = 2
    min_separation_frac: float = 0.4
    max_straight_share: float = 0.4
    detour_bins: tuple[float, ...] = (1.05, 1.2, 1.5)
    keepout: KeepoutCfg = field(default_factory=KeepoutCfg)
    smooth: SmoothCfg = field(default_factory=SmoothCfg)
    dedupe_dist_m: float = 0.5
    route_sample_frac: float = 0.25
    valid_sample_frac: float = 0.1
    planner: str = "batch"
    query_preset: str = "balanced"
    max_attempts_per_query: int = 50


@dataclass(frozen=True)
class SplitCfg:
    train: tuple[str, ...] = ()
    val: tuple[str, ...] = ()
    test: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatasetCfg:
    n_waypoints: int = 64
    height_norm_m: float = 5.0
    split: SplitCfg = field(default_factory=SplitCfg)


@dataclass(frozen=True)
class VizCfg:
    hillshade_azimuth_deg: float = 315
    hillshade_altitude_deg: float = 45
    preview_max_side_px: int = 2048
    cost_preview_preset: str = "balanced"
    blind_check_n: int = 20


@dataclass(frozen=True)
class Config:
    seed: int = 0
    paths: PathsCfg = field(default_factory=PathsCfg)
    site: SiteCfg = field(default_factory=SiteCfg)
    scale: ScaleCfg = field(default_factory=ScaleCfg)
    grid: GridCfg = field(default_factory=GridCfg)
    validity: ValidityCfg = field(default_factory=ValidityCfg)
    align: AlignCfg = field(default_factory=AlignCfg)
    kart: KartCfg = field(default_factory=KartCfg)
    terrain: TerrainCfg = field(default_factory=TerrainCfg)
    scan: ScanCfg = field(default_factory=ScanCfg)
    geometry: GeometryCfg = field(default_factory=GeometryCfg)
    semantics: SemanticsCfg = field(default_factory=SemanticsCfg)
    belief: BeliefCfg = field(default_factory=BeliefCfg)
    fusion: FusionCfg = field(default_factory=FusionCfg)
    tiles: TilesCfg = field(default_factory=TilesCfg)
    expert: ExpertCfg = field(default_factory=ExpertCfg)
    dataset: DatasetCfg = field(default_factory=DatasetCfg)
    viz: VizCfg = field(default_factory=VizCfg)


# ---------------------------------------------------------------- to dict

def _plain(obj: Any) -> Any:
    """Convert dataclasses / tuples to plain dicts / lists."""
    if is_dataclass(obj):
        if isinstance(obj, FusionCfg):
            return {"presets": {n: list(w) for n, w in obj.presets}}
        return {f.name: _plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (tuple, list)):
        return [_plain(x) for x in obj]
    return obj


def config_to_dict(cfg: Config) -> dict:
    """Plain nested dict (lists, no tuples), suitable for meta.json."""
    return _plain(cfg)


# ---------------------------------------------------------------- merging

def _check_keys(overlay: Any, base: Any, prefix: str) -> None:
    """Reject keys in ``overlay`` absent from ``base``; names the dotted key."""
    if not isinstance(overlay, dict):
        raise ValueError(f"config key {prefix!r} must be a mapping")
    for key, val in overlay.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if key not in base:
            raise ValueError(f"unknown config key: {dotted}")
        if dotted == "fusion.presets":
            if not isinstance(val, dict):
                raise ValueError(f"config key {dotted!r} must be a mapping")
        elif isinstance(base[key], dict):
            _check_keys(val, base[key], dotted)


def _merge(base: dict, overlay: dict) -> None:
    """Deep-merge ``overlay`` into ``base`` in place."""
    for key, val in overlay.items():
        if isinstance(base.get(key), dict) and isinstance(val, dict):
            _merge(base[key], val)
        else:
            base[key] = copy.deepcopy(val)


def _read_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


# ---------------------------------------------------------------- coercion

def _num(key: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{key}: expected a number, got {v!r}")
    return v


def _int(key: str, v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{key}: expected an integer, got {v!r}")
    return v


def _str(key: str, v: Any) -> str:
    if not isinstance(v, str):
        raise ValueError(f"{key}: expected a string, got {v!r}")
    return v


def _seq(key: str, v: Any, n: int | None = None) -> list:
    if not isinstance(v, (list, tuple)):
        raise ValueError(f"{key}: expected a list, got {v!r}")
    if n is not None and len(v) != n:
        raise ValueError(f"{key}: expected {n} values, got {len(v)}")
    return list(v)


def _nums(key: str, v: Any, n: int | None = None) -> tuple:
    return tuple(_num(key, x) for x in _seq(key, v, n))


def _require(cond: bool, key: str, msg: str) -> None:
    if not cond:
        raise ValueError(f"{key}: {msg}")


# ---------------------------------------------------------------- building

def _build_site(d: dict) -> SiteCfg:
    crop = d["crop_m"]
    if crop is not None:
        crop = _nums("site.crop_m", crop, 4)
        x0, y0, x1, y1 = crop
        _require(x0 >= 0 and y0 >= 0, "site.crop_m", "x0 and y0 must be >= 0")
        _require(x1 > x0 and y1 > y0, "site.crop_m", "need x1 > x0 and y1 > y0")
    mip = _int("site.max_image_pixels", d["max_image_pixels"])
    _require(mip >= 1, "site.max_image_pixels", "must be >= 1")
    gv = _int("site.gray_value", d["gray_value"])
    _require(0 <= gv <= 255, "site.gray_value", "must be in [0, 255]")
    return SiteCfg(crop, mip, gv)


def _build_flat(cls, name: str, d: dict, ints=(), strs=()):
    """Build a flat section, checking each field's type by name group."""
    out = {}
    for f in fields(cls):
        k = f"{name}.{f.name}"
        v = d[f.name]
        if f.name in ints:
            out[f.name] = _int(k, v)
        elif f.name in strs:
            out[f.name] = _str(k, v)
        else:
            out[f.name] = _num(k, v)
    return cls(**out)


def _build_fusion(d: dict) -> FusionCfg:
    presets = []
    for name, w in d["presets"].items():
        key = f"fusion.presets.{name}"
        _require(isinstance(name, str) and name != "", "fusion.presets", "preset names must be strings")
        _require(name != RESERVED_PRESET, key, f"'{RESERVED_PRESET}' is a reserved name")
        wg, ws = _nums(key, w, 2)
        _require(wg >= 0 and ws >= 0, key, "weights must be >= 0")
        presets.append((name, (wg, ws)))
    return FusionCfg(tuple(presets))


def _build_expert(d: dict) -> ExpertCfg:
    p = "expert."
    ko, sm = d["keepout"], d["smooth"]
    bins = _nums(p + "detour_bins", d["detour_bins"])
    _require(len(bins) > 0 and bins[0] >= 1 and all(a < b for a, b in zip(bins, bins[1:])),
             p + "detour_bins", "must be strictly increasing and all >= 1")
    size = _nums(p + "keepout.size_m", ko["size_m"], 2)
    _require(0 < size[0] <= size[1], p + "keepout.size_m", "need 0 < lo <= hi")
    qs = _num(p + "keepout.query_share", ko["query_share"])
    _require(0 <= qs <= 1, p + "keepout.query_share", "must be in [0, 1]")
    mz = _int(p + "keepout.max_zones", ko["max_zones"])
    _require(mz >= 0, p + "keepout.max_zones", "must be >= 0")
    tol = _num(p + "smooth.shortcut_tol", sm["shortcut_tol"])
    _require(tol >= 0, p + "smooth.shortcut_tol", "must be >= 0")
    marg = _num(p + "smooth.cost_margin", sm["cost_margin"])
    _require(marg >= 0, p + "smooth.cost_margin", "must be >= 0")
    st = _nums(p + "smooth.strengths", sm["strengths"])
    _require(len(st) > 0 and st[-1] >= 0 and all(a > b for a, b in zip(st, st[1:])),
             p + "smooth.strengths", "must be non-empty, strictly decreasing, all >= 0")
    la = _int(p + "smooth.shortcut_lookahead", sm["shortcut_lookahead"])
    _require(la >= 1, p + "smooth.shortcut_lookahead", "must be >= 1")
    vsf = _num(p + "valid_sample_frac", d["valid_sample_frac"])
    _require(0 < vsf <= 1, p + "valid_sample_frac", "must be in (0, 1]")
    q = _int(p + "queries_per_tile", d["queries_per_tile"])
    _require(q >= 1, p + "queries_per_tile", "must be >= 1")
    cf = _num(p + "candidate_factor", d["candidate_factor"])
    _require(cf >= 1, p + "candidate_factor", "must be >= 1")
    msf = _num(p + "min_separation_frac", d["min_separation_frac"])
    _require(0 < msf < 1.5, p + "min_separation_frac", "must be in (0, 1.5)")
    mss = _num(p + "max_straight_share", d["max_straight_share"])
    _require(0 <= mss <= 1, p + "max_straight_share", "must be in [0, 1]")
    dd = _num(p + "dedupe_dist_m", d["dedupe_dist_m"])
    _require(dd >= 0, p + "dedupe_dist_m", "must be >= 0")
    rsf = _num(p + "route_sample_frac", d["route_sample_frac"])
    _require(0 < rsf <= 1, p + "route_sample_frac", "must be in (0, 1]")
    pl = _str(p + "planner", d["planner"])
    _require(pl in ("batch", "astar"), p + "planner", "must be 'batch' or 'astar'")
    qp = _str(p + "query_preset", d["query_preset"])
    ma = _int(p + "max_attempts_per_query", d["max_attempts_per_query"])
    _require(ma >= 1, p + "max_attempts_per_query", "must be >= 1")
    return ExpertCfg(q, cf, msf, mss, bins, KeepoutCfg(qs, mz, size),
                     SmoothCfg(tol, marg, st, la), dd, rsf, vsf, pl, qp, ma)


def _build_dataset(d: dict) -> DatasetCfg:
    nw = _int("dataset.n_waypoints", d["n_waypoints"])
    _require(nw >= 2, "dataset.n_waypoints", "must be >= 2")
    hn = _num("dataset.height_norm_m", d["height_norm_m"])
    _require(hn > 0, "dataset.height_norm_m", "must be > 0")
    parts = {}
    seen: dict[str, str] = {}
    for part in ("train", "val", "test"):
        key = f"dataset.split.{part}"
        names = tuple(_str(key, x) for x in _seq(key, d["split"][part]))
        for n in names:
            _require(n not in seen, key, f"site {n!r} already in split {seen.get(n)!r}")
            seen[n] = part
        parts[part] = names
    return DatasetCfg(nw, hn, SplitCfg(**parts))


def _from_dict(d: dict) -> Config:
    """Validate a fully merged dict and build the Config."""
    seed = _int("seed", d["seed"])
    paths = PathsCfg(_str("paths.sites_dir", d["paths"]["sites_dir"]),
                     _str("paths.data_dir", d["paths"]["data_dir"]))
    site = _build_site(d["site"])

    scale = _build_flat(ScaleCfg, "scale", d["scale"])
    for f in ("xy", "z"):
        _require(getattr(scale, f) > 0, f"scale.{f}", "must be > 0")

    grid = _build_flat(GridCfg, "grid", d["grid"], ints=("max_cells_per_side",))
    _require(grid.cell_size_m > 0, "grid.cell_size_m", "must be > 0")
    _require(grid.max_cells_per_side >= 1, "grid.max_cells_per_side", "must be >= 1")
    _require(grid.height_smooth_sigma_cells >= 0, "grid.height_smooth_sigma_cells", "must be >= 0")

    validity = _build_flat(ValidityCfg, "validity", d["validity"], ints=("min_gray_region_px",))
    _require(validity.min_gray_region_px >= 1, "validity.min_gray_region_px", "must be >= 1")
    align = _build_flat(AlignCfg, "align", d["align"], ints=("chunk_rows",))
    _require(align.chunk_rows >= 1, "align.chunk_rows", "must be >= 1")

    kart = _build_flat(KartCfg, "kart", d["kart"])
    for f in ("width_m", "length_m", "max_step_m"):
        _require(getattr(kart, f) > 0, f"kart.{f}", "must be > 0")
    _require(0 < kart.max_slope_deg < 90, "kart.max_slope_deg", "must be in (0, 90)")
    _require(kart.inflate_radius_m >= 0, "kart.inflate_radius_m", "must be >= 0")

    terrain = _build_flat(TerrainCfg, "terrain", d["terrain"], ints=("step_cells", "block_rows"))
    for f in ("robot_width_m", "max_step_m", "field_cap_m"):
        _require(getattr(terrain, f) > 0, f"terrain.{f}", "must be > 0")
    _require(0 < terrain.max_slope_rad < np.pi / 2, "terrain.max_slope_rad", "must be in (0, pi/2)")
    _require(terrain.ground_window_m >= 0, "terrain.ground_window_m", "must be >= 0")
    _require(terrain.step_cells >= 1, "terrain.step_cells", "must be >= 1")
    _require(terrain.block_rows >= 1, "terrain.block_rows", "must be >= 1")

    scan = _build_flat(ScanCfg, "scan", d["scan"], ints=("window_cells", "stride_cells", "tile_cells", "workers",
                                                         "n_pairs", "n_sources", "top_k", "open_top_k",
                                                         "preview_stride"))
    for f in ("window_cells", "stride_cells", "tile_cells", "workers", "n_pairs", "n_sources", "top_k",
              "preview_stride"):
        _require(getattr(scan, f) >= 1, f"scan.{f}", "must be >= 1")
    _require(scan.open_top_k >= 0, "scan.open_top_k", "must be >= 0")
    _require(scan.n_sources <= scan.n_pairs, "scan.n_sources", "must be <= scan.n_pairs")
    _require(scan.window_cells % scan.stride_cells == 0, "scan.stride_cells", "must divide scan.window_cells")
    _require(0 <= scan.free_share_min <= scan.free_share_max <= 1, "scan.free_share_min",
             "need 0 <= free_share_min <= free_share_max <= 1")
    for f in ("min_connected_share", "max_unknown_share", "max_patch_share", "open_obstacle_max"):
        _require(0 <= getattr(scan, f) <= 1, f"scan.{f}", "must be in [0, 1]")
    for f in ("max_detour_p90", "bend_detour"):
        _require(getattr(scan, f) >= 1, f"scan.{f}", "must be >= 1")
    _require(scan.open_min_hill_m >= 0, "scan.open_min_hill_m", "must be >= 0")
    _require(0 < scan.min_separation_frac < 1, "scan.min_separation_frac", "must be in (0, 1)")

    geometry = _build_flat(GeometryCfg, "geometry", d["geometry"])
    _require(geometry.slope_power > 0, "geometry.slope_power", "must be > 0")

    sd = d["semantics"]
    prov = _str("semantics.provider", sd["provider"])
    _require(prov in ("belief", "zero", "file"), "semantics.provider",
             "must be belief, zero or file")
    fp = sd["file_path"]
    if fp is not None:
        fp = _str("semantics.file_path", fp)
    _require(prov != "file" or fp is not None, "semantics.file_path",
             "required when provider is 'file'")
    semantics = SemanticsCfg(prov, fp)

    belief = _build_flat(BeliefCfg, "belief", d["belief"], ints=("patch_cells", "n_resamples"))
    _require(belief.patch_cells >= 1, "belief.patch_cells", "must be >= 1")
    _require(0 <= belief.prior_score <= 1, "belief.prior_score", "must be in [0, 1]")
    _require(belief.prior_weight > 0, "belief.prior_weight", "must be > 0")
    _require(belief.n_resamples >= 1, "belief.n_resamples", "must be >= 1")
    _require(0 <= belief.alpha < 1, "belief.alpha", "must be in [0, 1)")
    _require(belief.soft_edge_cells >= 0, "belief.soft_edge_cells", "must be >= 0")

    fusion = _build_fusion(d["fusion"])
    tiles = _build_flat(TilesCfg, "tiles", d["tiles"], ints=("size_cells", "stride_cells"))
    _require(tiles.size_cells >= 1, "tiles.size_cells", "must be >= 1")
    _require(tiles.stride_cells >= 1, "tiles.stride_cells", "must be >= 1")

    expert = _build_expert(d["expert"])
    dataset = _build_dataset(d["dataset"])

    viz = _build_flat(VizCfg, "viz", d["viz"], ints=("preview_max_side_px", "blind_check_n"),
                      strs=("cost_preview_preset",))
    _require(viz.preview_max_side_px >= 1, "viz.preview_max_side_px", "must be >= 1")
    _require(viz.blind_check_n >= 0, "viz.blind_check_n", "must be >= 0")
    _require(viz.cost_preview_preset == RESERVED_PRESET
             or viz.cost_preview_preset in fusion.preset_names(),
             "viz.cost_preview_preset", "must be a fusion preset name or 'shortest'")
    _require(expert.query_preset == RESERVED_PRESET or expert.query_preset in fusion.preset_names(),
             "expert.query_preset", "must be a fusion preset name or 'shortest'")
    return Config(seed, paths, site, scale, grid, validity, align, kart, terrain, scan, geometry, semantics,
                  belief, fusion, tiles, expert, dataset, viz)


# ---------------------------------------------------------------- public API

def load_config(path: str | Path | None, override_path: str | Path | None = None) -> Config:
    """Load ``path`` then ``override_path`` onto the built-in defaults.

    Unknown keys (any depth) and out-of-range values raise ValueError naming
    the dotted key.  ``path`` may be None to use the pure defaults.
    """
    overlays = [_read_yaml(p) for p in (path, override_path) if p is not None]
    return config_from_dict(*overlays)


def config_from_dict(*overlays: dict) -> Config:
    """Merge nested dicts (same shape as the YAML) onto the defaults, in order.

    Same validation as ``load_config``; used by tests and callers that build
    configs in code.
    """
    merged = config_to_dict(Config())
    for overlay in overlays:
        _check_keys(overlay, merged, "")
        _merge(merged, overlay)
    return _from_dict(merged)


def _flatten(obj: Any, prefix: str, out: dict) -> None:
    if isinstance(obj, dict) and obj:
        for k, v in obj.items():
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    else:
        out[prefix] = obj


def config_hash(cfg: Config, prefixes: list[str] | tuple[str, ...]) -> str:
    """16-hex digest over the leaves whose dotted key matches a prefix.

    A prefix matches a key equal to it or starting with ``prefix + "."``.
    Lists are leaves.  Canonical JSON: sorted keys, compact separators.
    """
    flat: dict = {}
    _flatten(config_to_dict(cfg), "", flat)
    picked = {k: v for k, v in flat.items()
              if any(k == p or k.startswith(p + ".") for p in prefixes)}
    text = json.dumps(picked, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _crc(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def rng_for(seed: int, site_name: str, tile_id: int | str | None,
            stage_name: str) -> np.random.Generator:
    """Generator derived from (seed, site, tile, stage) via CRC32 + SeedSequence.

    ``tile_id`` is converted with ``str()``, so None becomes the string "None"
    (and 3 and "3" give the same stream).  Python's ``hash`` is never used.
    """
    ss = np.random.SeedSequence([int(seed), _crc(site_name), _crc(str(tile_id)), _crc(stage_name)])
    return np.random.Generator(np.random.PCG64(ss))
