"""Fetch, scan and render a list of places, then write the gallery page.

    uv run python scripts/build_places.py [--override configs/kart_tenth.yaml] [--want 12]

For each place in ``PLACES``, in order, until ``--want`` of them are done:

1. skip it if the elevation service has nothing as fine as 1 m at its hint;
2. fetch a 2048 m square of 1 m elevation, aimed at mixed ground near the hint (fetch_3dep ``--aim``);
3. skip it if under ``MIN_STEEP`` or over ``MAX_STEEP`` of it is steeper than 20 degrees;
4. scan it (terrainpath.scan): classify the square, rank its windows, build the picked candidates.

A place whose scan is already on disk counts as done and is not touched, so the script can be run
again after a failure. Every place's outcome goes to ``<data_dir>/places_log.json`` and its kind to
``<data_dir>/places.json`` for the gallery. The hints are rough; the aim step moves them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

MIN_STEEP, MAX_STEEP = 0.02, 0.45
MAX_RESOLUTION_M = 1.5

# name, latitude, longitude, kind of ground. Already fetched by hand: UCSD, AlgodonesDunes,
# FontsPointBadlands (and BorregoBadlands, aimed too far north).
PLACES = [
    ("MoabSlickrock", 38.5900, -109.5150, "Sandstone domes and fins"),
    ("AmboyCrater", 34.5440, -115.7900, "Cinder cone and lava field"),
    ("DrumhellerChannels", 46.9700, -119.2000, "Basalt buttes and flood channels"),
    ("PalouseHills", 46.8800, -117.2500, "Rolling loess farmland"),
    ("LoessHills", 41.8500, -95.9500, "Steep loess ridges with terracettes"),
    ("AlabamaHills", 36.6050, -118.1200, "Granite boulder piles"),
    ("SunsetCrater", 35.3640, -111.5030, "Cinder cone and lava flow"),
    ("BistiBadlands", 36.2650, -108.2500, "Clay badlands and hoodoos"),
    ("TwinPeaksSF", 37.7520, -122.4470, "City streets on steep hills"),
    ("MammothCaveKarst", 37.0700, -86.0600, "Sinkhole plain"),
    ("WhiteSands", 32.8000, -106.2700, "Gypsum dunes"),
    ("CratersOfTheMoon", 43.4350, -113.5400, "Lava flows and spatter cones"),
    ("KettleMoraine", 43.6600, -88.1900, "Glacial kettles and ridges"),
    ("MimaMounds", 46.9050, -123.0470, "Fields of low mounds"),
    ("ArchesFins", 38.7830, -109.5950, "Sandstone fins"),
    ("DeathValleyFan", 36.2300, -116.7700, "Alluvial fan with washes"),
    ("GreatSandDunes", 37.7500, -105.5500, "Tall sand dunes"),
    ("CarrollCanyon", 32.8900, -117.1500, "Mesa, canyon and quarry"),
]
KNOWN_KINDS = {"UCSD": "Campus on a mesa, canyons, freeway cut", "AlgodonesDunes": "Sand dunes",
               "FontsPointBadlands": "Eroded badlands, gullies",
               "BorregoBadlands": "Aimed too far north: flat mesa above the badlands"}


def main(argv=None) -> int:
    import fetch_3dep as F

    from terrainpath.config import load_config
    from terrainpath.gallery import NOTES_NAME, write_gallery
    from terrainpath.scan import run_scan

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--override", default="configs/kart_tenth.yaml")
    p.add_argument("--want", type=int, default=12)
    p.add_argument("--passes", type=int, default=10, help="times to go down the list while places fail")
    p.add_argument("--wait-s", type=float, default=300.0, help="seconds between passes")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.override)
    data, sites = Path(cfg.paths.data_dir), Path(cfg.paths.sites_dir)
    data.mkdir(parents=True, exist_ok=True)
    log_path = data / "places_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {}

    def save():
        with open(log_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(log, indent=1, sort_keys=True) + "\n")
        notes = {name: {"kind": kind} for name, kind in KNOWN_KINDS.items()}
        notes.update({name: {"kind": kind} for name, _, _, kind in PLACES})
        with open(data / NOTES_NAME, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(notes, indent=1, sort_keys=True) + "\n")

    for n_pass in range(1, args.passes + 1):
        done, failed = one_pass(args, cfg, data, sites, log, save, F, run_scan)
        if done >= args.want or not failed:
            break
        if n_pass < args.passes:
            print(f"pass {n_pass}: {done} done, {failed} failed (service errors); waiting {args.wait_s} s", flush=True)
            time.sleep(args.wait_s)
    save()
    print(f"gallery: {write_gallery(data)}  ({done} of the listed places done)", flush=True)
    return 0


def one_pass(args, cfg, data, sites, log, save, F, run_scan) -> tuple[int, int]:
    """Work down the list once. Returns (places done, places that failed and may work later)."""
    done = failed = 0
    for name, lat, lon, kind in PLACES:
        if done >= args.want:
            break
        t0 = time.time()
        entry = log.get(name, {})
        try:
            scan_path = data / "scan" / name / "scan.json"
            if scan_path.is_file():
                picked = json.loads(scan_path.read_text(encoding="utf-8")).get("picked") or []
                done += bool(picked)                       # a place with no candidate does not count
                print(f"[{name}] already scanned, {len(picked)} candidates", flush=True)
                continue
            if entry.get("status") in ("no 1 m data", "too flat", "too steep"):
                print(f"[{name}] skipped before: {entry['status']}", flush=True)
                continue
            if not (sites / name / "dem.json").is_file():
                res = F.best_resolution_m(lat, lon)
                if res > MAX_RESOLUTION_M:
                    log[name] = {"status": "no 1 m data", "best_resolution_m": res, "kind": kind}
                    print(f"[{name}] no 1 m data (best {res:g} m)", flush=True)
                    save()
                    continue
                meta = F.fetch_site(name, lat, lon, sites_dir=sites, aimed=True)
            else:
                meta = json.loads((sites / name / "dem.json").read_text(encoding="utf-8"))
            steep = meta["share_steeper_than_20_deg"]
            entry = {"kind": kind, "steep_share_1m": steep, "aim": meta.get("aim"),
                     "relief_m": meta["height_max_m"] - meta["height_min_m"], "bytes": meta.get("bytes")}
            if not MIN_STEEP <= steep <= MAX_STEEP:
                entry["status"] = "too flat" if steep < MIN_STEEP else "too steep"
                log[name] = entry
                print(f"[{name}] {entry['status']}: {steep:.1%} steeper than 20 deg", flush=True)
                save()
                continue
            print(f"[{name}] fetched, {steep:.1%} steeper than 20 deg; scanning", flush=True)
            res = run_scan(name, cfg, log=lambda *_: None)
            n_pass = sum(1 for w in res["windows"] if w["passes"])
            entry.update(status="scanned", label_share=res["label_share"], windows_passing=n_pass,
                         candidates=len(res["picked"]), seconds=round(time.time() - t0))
            log[name] = entry
            done += bool(res["picked"])
            ls = res["label_share"]
            print(f"[{name}] scanned in {entry['seconds']} s: traversable {ls['traversable']:.1%}, "
                  f"step {ls['step']:.1%}, slope {ls['slope']:.1%}; {n_pass} windows pass, "
                  f"{len(res['picked'])} candidates", flush=True)
        except Exception as exc:  # noqa: BLE001  one place failing must not stop the rest
            failed += 1
            log[name] = {**entry, "kind": kind, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"[{name}] FAILED: {type(exc).__name__}: {exc}", flush=True)
            if not isinstance(exc, RuntimeError):
                traceback.print_exc()
        save()
    return done, failed


if __name__ == "__main__":
    sys.exit(main())
