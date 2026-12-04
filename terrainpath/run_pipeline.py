"""Command-line runner: builds one round of the pipeline for one site (implementation.md 7.12).

Stages, in order. Once per site: ``align``, ``geometry``, ``queries``. Per round: ``semantics``,
``expert``, ``compare``, ``previews``, ``dataset``.

Two more stages run only when named in ``--stages``, right after ``align``: ``terrain`` (the
classified height map by the kart's rules, terrainpath/terrain.py) and ``view3d`` (a 3D page and a
PNG of it, terrainpath/view3d.py; it runs ``terrain`` first when its files are missing). The other
stages do not read their files yet.

Rules
-----
* The once-per-site stages are always run in order (each one's own skip logic decides whether
  there is work) whenever a per-round stage is requested, because later stages need the site grid,
  the tiles and the queries. Naming only site stages (e.g. ``--stages align``) runs the site stages
  up to the last one named.
* A requested per-round stage whose input file is missing pulls in the stage that makes it
  (``expert`` needs ``round_<n>/sem_cost.npy``; ``previews`` needs ``sem_cost.npy``,
  ``sem_count.npy`` and ``routes.jsonl``; ``dataset`` and ``compare`` (round > 0) need
  ``routes.jsonl``). The log says so. An input that exists is never rebuilt on that account.
* The raw-site description is printed from ``align.meta.json``'s grid meta on every run, whether
  or not align ran.
* "Skipped (up to date)" means the stage's own skip logic left its output files untouched
  (checked by file size and modification time, never written into any output).
* Nothing is written outside ``paths.data_dir``; no file contains a timestamp.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np

SITE_STAGES = ("align", "geometry", "queries")
ROUND_STAGES = ("semantics", "expert", "compare", "previews", "dataset")
STAGES = SITE_STAGES + ROUND_STAGES
OPT_STAGES = ("terrain", "view3d")      # only when named; run right after align
ALL_STAGES = STAGES + OPT_STAGES

PREVIEW_META = "previews.meta.json"
COMPARE_NAME = "compare.json"


# ------------------------------------------------------------------ small helpers

def _stamp(paths) -> tuple:
    """(size, mtime_ns) per path, None for a missing path; changes whenever a file is rewritten."""
    out = []
    for p in paths:
        try:
            st = Path(p).stat()
            out.append((st.st_size, st.st_mtime_ns))
        except OSError:
            out.append(None)
    return tuple(out)


def _sha16(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_text_if_changed(path: Path, text: str) -> bool:
    """Write ``text`` unless the file already holds exactly it. Returns True when written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    tmp.replace(path)
    return True


def _json_text(obj) -> str:
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


def _num(x, nd=3):
    return f"{x:.{nd}g}" if isinstance(x, float) else str(x)


def list_sites(cfg) -> list[str]:
    """Sub-folders of ``paths.sites_dir`` holding a ``*.world``, a ``model.sdf`` or a ``dem.json``."""
    root = Path(cfg.paths.sites_dir)
    if not root.is_dir():
        return []
    names = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and (any(d.glob("*.world")) or (d / "model.sdf").is_file() or (d / "dem.json").is_file()):
            names.append(d.name)
    return names


# ------------------------------------------------------------------ per-stage helpers

def _site_description(site_grid) -> str:
    raw = site_grid.meta.get("raw_site", {})
    if not raw:
        return f"site {site_grid.name}"
    return (f"site {raw['name']}: extent {_num(raw['extent_ew_m'])} x {_num(raw['extent_ns_m'])} m, "
            f"height range {_num(raw['height_range_m'])} m, "
            f"height map {raw['height_side_px']} px ({raw['height_bit_depth']}-bit, "
            f"{_num(raw['height_m_per_px_ew'])} x {_num(raw['height_m_per_px_ns'])} m/px), "
            f"aerial {raw['aerial_side_px']} px ({_num(raw['aerial_m_per_px_ew'])} m/px, padding "
            f"{raw['aerial_padding_cols_px']} cols x {raw['aerial_padding_rows_px']} rows px)")


def _stage_compare(folder: Path, rnd: int, cfg, force: bool) -> dict:
    from .expert import compare_rounds, summary_compare

    out = folder / f"round_{rnd}" / COMPARE_NAME
    if rnd <= 0:
        return {"status": "none", "detail": "no earlier round to compare with (round 0)"}
    prev = folder / f"round_{rnd - 1}" / "routes.jsonl"
    cur = folder / f"round_{rnd}" / "routes.jsonl"
    if not prev.is_file():
        return {"status": "none", "detail": f"round_{rnd - 1}/routes.jsonl does not exist, nothing written"}
    rows = compare_rounds(_read_jsonl(prev), _read_jsonl(cur), cfg)
    summary = summary_compare(rows, cfg)
    doc = {"round": rnd, "against_round": rnd - 1, "rows": rows, "summary": summary}
    wrote = _write_text_if_changed(out, _json_text(doc))
    return {"status": "ran" if wrote else "skipped", "summary": summary}


def _preview_plan(folder: Path, sg, tiles, queries, rnd: int, cfg):
    """(file names, {tile_id: (tile, [route dicts])}) the previews stage produces."""
    routes = _read_jsonl(folder / f"round_{rnd}" / "routes.jsonl")
    by_q: dict[str, list] = {}
    for r in routes:
        by_q.setdefault(r["query_id"], []).append(r)
    first: dict[str, dict] = {}
    for q in queries:
        first.setdefault(str(q["tile_id"]), q)
    tile_by_id = {str(t["tile_id"]): t for t in tiles}
    per_tile = {}
    for tid in sorted(first):
        rs = by_q.get(first[tid]["query_id"], [])
        if rs and tid in tile_by_id:
            per_tile[tid] = (tile_by_id[tid], first[tid]["query_id"], rs)
    names = [f"cost_{cfg.viz.cost_preview_preset}.png", "belief.png"]
    names += [f"routes_{tid}.png" for tid in per_tile]
    return names, per_tile


def _stage_previews(folder: Path, sg, tiles, queries, rnd: int, cfg, force: bool) -> dict:
    from .config import config_hash
    from .fusion import expert_cost_map, fuse_cost, preset_weights
    from .viz import save_belief_preview, save_cost_preview, save_routes_preview

    rdir = folder / f"round_{rnd}"
    out = rdir / "previews"
    names, per_tile = _preview_plan(folder, sg, tiles, queries, rnd, cfg)
    inputs = {
        "routes.jsonl": _sha16(rdir / "routes.jsonl"),
        "sem_cost.npy": _sha16(rdir / "sem_cost.npy"),
        "sem_count.npy": _sha16(rdir / "sem_count.npy"),
        "geom_cost.npy": _sha16(folder / "geom_cost.npy"),
        "blocked_inflated.npy": _sha16(folder / "blocked_inflated.npy"),
    }
    digest = config_hash(cfg, ("viz", "fusion", "belief.patch_cells", "grid.cell_size_m"))
    meta_path = out / PREVIEW_META
    if not force and meta_path.is_file() and all((out / n).is_file() for n in names):
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("config_hash") == digest and old.get("inputs") == inputs and old.get("files") == names:
                return {"status": "skipped", "files": names}
        except (OSError, ValueError):
            pass

    out.mkdir(parents=True, exist_ok=True)
    preset = cfg.viz.cost_preview_preset
    geom = np.load(folder / "geom_cost.npy", mmap_mode="r")
    infl = np.load(folder / "blocked_inflated.npy", mmap_mode="r")
    sem = np.load(rdir / "sem_cost.npy", mmap_mode="r")
    cnt = np.load(rdir / "sem_count.npy", mmap_mode="r")
    wg, ws = preset_weights(cfg, preset)
    cost = expert_cost_map(fuse_cost(np.asarray(geom), np.asarray(sem), wg, ws), np.asarray(infl))
    save_cost_preview(cost, out / f"cost_{preset}.png", cfg,
                      title=f"{sg.name} round {rnd}: {preset} cost (blocked = inflated mask)")
    save_belief_preview(np.asarray(sem), np.asarray(cnt), out / "belief.png", cfg, cfg.belief.patch_cells)
    for tid, (tile, qid, rs) in per_tile.items():
        s, r0, c0 = int(tile["size"]), int(tile["row0"]), int(tile["col0"])
        rgb = np.asarray(sg.rgb[r0:r0 + s, c0:c0 + s])
        routes = [{"polyline_uv": r["waypoints_uv"], "presets": r["presets"],
                   "is_shortest": r["is_shortest"]} for r in rs]
        save_routes_preview(rgb, routes, out / f"routes_{tid}.png", cfg,
                            title=f"{sg.name} round {rnd} {qid}")
    meta = {"stage": "previews", "round": rnd, "config_hash": digest, "inputs": inputs, "files": names}
    _write_text_if_changed(meta_path, _json_text(meta))
    return {"status": "ran", "files": names}


def _stage_dataset(folder: Path, site: str, rnd: int, cfg, force: bool) -> dict:
    from .dataset import run_dataset

    sp = cfg.dataset.split
    if site not in set(sp.train) | set(sp.val) | set(sp.test):
        return {"status": "none", "detail": f"site {site} is in no dataset.split list; dataset stage skipped"}
    rep_path = Path(cfg.paths.data_dir) / "dataset" / f"round_{rnd}" / "report.json"
    idx_path = rep_path.with_name("index.jsonl")
    before = _stamp([rep_path, idx_path])
    report = run_dataset(rnd, cfg, force)
    ran = _stamp([rep_path, idx_path]) != before
    return {"status": "ran" if ran else "skipped", "report": {
        k: report[k] for k in ("ok", "n_records", "n_train", "n_baseline", "n_failures")}}


# ------------------------------------------------------------------ run

def run(site_name, cfg, round=0, stages=None, force=False, log=print) -> dict:
    """Build one round of one site. Returns ``{stage: summary dict}`` for every stage that was
    considered; each summary has ``status`` ("ran", "skipped" or "none") plus stage numbers."""
    from .align import run_align
    from .expert import run_expert, run_queries
    from .geometry import run_geometry
    from .semantics import run_semantics

    rnd = int(round)
    if rnd < 0:
        raise ValueError(f"round must be >= 0, got {rnd}")
    wanted = list(STAGES if stages is None else stages)
    bad = [s for s in wanted if s not in ALL_STAGES]
    if bad:
        raise ValueError(f"unknown stage(s) {bad}; valid stages: {', '.join(ALL_STAGES)}")

    site_folder = Path(cfg.paths.sites_dir) / site_name
    folder = Path(cfg.paths.data_dir) / site_name
    if not site_folder.is_dir():
        found = list_sites(cfg)
        raise FileNotFoundError(
            f"site folder not found: {site_folder} (sites found: {', '.join(found) if found else 'none'})")
    rdir = folder / f"round_{rnd}"
    sem_files = [rdir / "sem_cost.npy", rdir / "sem_count.npy"]
    routes_path = rdir / "routes.jsonl"

    # ---- which stages run (explicit request plus missing prerequisites)
    opt = [s for s in OPT_STAGES if s in wanted]
    want = set(wanted) - set(OPT_STAGES)
    round_wanted = want & set(ROUND_STAGES)
    reasons: dict[str, str] = {}

    def need(stage, why):
        if stage not in want:
            want.add(stage)
            reasons[stage] = why

    if round_wanted & {"previews", "dataset"} or ("compare" in want and rnd > 0):
        if not routes_path.is_file():
            need("expert", f"needed by {sorted(round_wanted & {'previews', 'dataset', 'compare'})[0]}: "
                           f"round_{rnd}/routes.jsonl is missing")
    if "expert" in want and not (rdir / "sem_cost.npy").is_file():
        need("semantics", f"needed by expert: round_{rnd}/sem_cost.npy is missing")
    if "previews" in want and not all(p.is_file() for p in sem_files):
        need("semantics", "needed by previews: round_%d semantic rasters are missing" % rnd)
    if want & set(ROUND_STAGES):
        site_needed = set(SITE_STAGES)
    elif not want:
        site_needed = {"align"}
    else:
        last = max(SITE_STAGES.index(s) for s in want)
        site_needed = set(SITE_STAGES[:last + 1])

    summaries: dict[str, dict] = {}

    def report(stage, summary, text):
        summaries[stage] = summary
        status = summary["status"]
        label = {"ran": "ran", "skipped": "skipped (up to date)", "none": "nothing to do"}[status]
        log(f"[{stage}] {label}" + (f": {text}" if text else ""))

    # ---- once-per-site stages
    sg = tiles = queries = None
    a_files = [folder / n for n in ("height.npy", "rgb.npy", "valid.npy", "tiles.jsonl", "align.meta.json")]
    before = _stamp(a_files)
    sg, tiles = run_align(site_folder, folder, cfg, force)
    ran = _stamp(a_files) != before
    log(_site_description(sg))
    report("align", {"status": "ran" if ran else "skipped", "grid_shape": list(sg.shape),
                     "n_tiles": len(tiles), "cell_size_m": sg.cell_size},
           f"grid {sg.shape[0]} x {sg.shape[1]} cells of {_num(sg.cell_size)} m, {len(tiles)} tiles "
           f"({cfg.tiles.size_cells}/{cfg.tiles.stride_cells})")
    if opt:
        from .terrain import OUTPUT_FILES as T_FILES, run_terrain
        from .view3d import run_view3d

        if "terrain" in opt or not all((folder / n).is_file() for n in T_FILES):
            if "terrain" not in opt:
                log("[terrain] running although not requested: needed by view3d")
            res = run_terrain(folder, cfg, force)
            s = res["summary"]
            ls = s["label_share"]
            report("terrain", {"status": "skipped" if res["skipped"] else "ran", "summary": s},
                   f"traversable {ls['traversable']:.1%}, step {ls['step']:.1%}, slope {ls['slope']:.1%}, "
                   f"unknown {ls['unknown']:.1%}; robot's centre fits on {s['share_robot_free']:.1%}, "
                   f"{s['largest_free_region_share']:.1%} of it connected")
            if s["step_rule_slope_deg"] < s["max_slope_deg"]:
                log(f"[terrain] note: at {_num(sg.cell_size)} m cells the step rule marks smooth ground steeper "
                    f"than {s['step_rule_slope_deg']:.1f} deg, below the {s['max_slope_deg']:.1f} deg slope limit; "
                    f"the kart's map uses 0.05 m cells")
        if "view3d" in opt:
            res = run_view3d(folder, site_name, cfg)
            report("view3d", {"status": "ran", "files": res["files"]}, ", ".join(res["files"]))
    if "geometry" in site_needed:
        res = run_geometry(folder, cfg, force)
        s = res["summary"]
        report("geometry", {"status": "skipped" if res["skipped"] else "ran", "summary": s},
               f"blocked {s['share_blocked']:.1%}, inflated {s['share_blocked_inflated']:.1%}, "
               f"median slope {_num(s['slope_deg_percentiles'].get('50', float('nan')), 3)} deg")
    if "queries" in site_needed:
        q_files = [folder / "queries.jsonl", folder / "queries.meta.json"]
        before = _stamp(q_files)
        queries = run_queries(folder, sg, tiles, cfg, force)
        ran = _stamp(q_files) != before
        report("queries", {"status": "ran" if ran else "skipped", "n_queries": len(queries)},
               f"{len(queries)} queries over {len(tiles)} tiles")
    if not (want & set(ROUND_STAGES)):
        return summaries
    if queries is None:  # defensive; queries are always built when a round stage runs
        queries = _read_jsonl(folder / "queries.jsonl")

    # ---- per-round stages, in order
    for stage in ROUND_STAGES:
        if stage not in want:
            continue
        if stage in reasons:
            log(f"[{stage}] running although not requested: {reasons[stage]}")
        if stage == "semantics":
            before = _stamp(sem_files + [rdir / "semantics.meta.json"])
            meta = run_semantics(folder, sg, rnd, cfg, force)
            ran = _stamp(sem_files + [rdir / "semantics.meta.json"]) != before
            st = meta["stats"]
            prov = meta.get("provenance", {})
            n_sc = prov.get("summary", {}).get("n_scores")
            report(stage, {"status": "ran" if ran else "skipped", "stats": st, "provenance": prov},
                   f"round {rnd}, provider {prov.get('provider')}, "
                   + (f"{n_sc} scores, " if n_sc is not None else "")
                   + f"cost min/mean/max {st['cost_min']:.3f}/{st['cost_mean']:.3f}/{st['cost_max']:.3f}")
        elif stage == "expert":
            e_files = [routes_path, rdir / "expert.meta.json"]
            before = _stamp(e_files)
            meta = run_expert(folder, sg, tiles, queries, rnd, cfg, force)
            ran = _stamp(e_files) != before
            s = meta["summary"]
            report(stage, {"status": "ran" if ran else "skipped", "summary": s},
                   f"{s['n_routes']} routes ({s['n_baseline_routes']} baseline) for {s['n_queries']} queries, "
                   f"{s['n_dropped_queries']} dropped")
        elif stage == "compare":
            res = _stage_compare(folder, rnd, cfg, force)
            if res["status"] == "none":
                report(stage, res, res["detail"])
            else:
                s = res["summary"]
                report(stage, res, f"vs round {rnd - 1}: {s['n_pairs']} pairs, mean moved "
                                   f"{s['mean_moved_m']:.3f} m, {s['share_moved']:.1%} moved")
        elif stage == "previews":
            res = _stage_previews(folder, sg, tiles, queries, rnd, cfg, force)
            report(stage, res, f"{len(res['files'])} images in round_{rnd}/previews")
        elif stage == "dataset":
            res = _stage_dataset(folder, site_name, rnd, cfg, force)
            if res["status"] == "none":
                report(stage, res, res["detail"])
            else:
                r = res["report"]
                report(stage, res, f"{r['n_records']} records ({r['n_train']} train, {r['n_baseline']} baseline), "
                                   f"check {'ok' if r['ok'] else 'FAILED'}")
    return summaries


# ------------------------------------------------------------------ CLI

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m terrainpath.run_pipeline",
        description="Build one round of the terrain pipeline for one site (no site: list sites).")
    p.add_argument("site", nargs="?", help="site folder name under paths.sites_dir")
    p.add_argument("--config", default="configs/default.yaml", help="base YAML config")
    p.add_argument("--override", default=None, help="second YAML merged on top of --config")
    p.add_argument("--round", type=int, default=0, help="round number (default 0)")
    p.add_argument("--stages", default=None,
                   help="comma-separated subset of: " + ",".join(STAGES) + " (default: all of these); "
                        "also " + ",".join(OPT_STAGES) + ", which run only when named")
    p.add_argument("--force", action="store_true", help="redo stages even when up to date")
    p.add_argument("--verbose", action="store_true", help="print the traceback on errors")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        stages = None
        if args.stages is not None:
            stages = [s.strip() for s in args.stages.split(",") if s.strip()]
            bad = [s for s in stages if s not in ALL_STAGES]
            if bad or not stages:
                raise ValueError(f"unknown stage(s) {bad or args.stages!r}; valid stages: {', '.join(ALL_STAGES)}")
        from .config import load_config

        cfg = load_config(args.config, args.override)
        if args.site is None:
            sites = list_sites(cfg)
            if sites:
                print(f"sites in {cfg.paths.sites_dir}:")
                for s in sites:
                    print(f"  {s}")
            else:
                print(f"no sites found in {cfg.paths.sites_dir}")
            return 0
        run(args.site, cfg, round=args.round, stages=stages, force=args.force)
        return 0
    except Exception as exc:  # noqa: BLE001  one clear line, non-zero exit
        msg = " ".join(str(exc).split())
        print(f"error: {type(exc).__name__}: {msg}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
