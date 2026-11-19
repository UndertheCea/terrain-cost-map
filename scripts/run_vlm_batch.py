"""Run the VLM (``scripts/run_vlm.py``) on 3 to 4 windows of every scanned place, then write the
gallery of all results (``terrainpath.vlm_gallery``).

Per place, from the scan's current picks (``data/kart10/scan/<place>/scan.json``, ``picked``):
the two most cluttered windows (the scan's own order, by detour), the remaining cluttered window
with the most relief (hills and plateaus), and one open window if the place has one.

Each window runs in its own process, ``--workers`` at a time; a window whose ``vlm_result.html``
exists is skipped, so the script can be run again after a failure. Each run's output goes to
``<out>/<window>/run.log``.

    uv run python scripts/run_vlm_batch.py              # choose, run, write the gallery
    uv run python scripts/run_vlm_batch.py --dry-run    # only print the choice
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def choose(scan_json: Path) -> list[tuple[str, str]]:
    """(candidate, why) for up to 4 windows of one place."""
    picked = json.loads(scan_json.read_text(encoding="utf-8")).get("picked", [])
    busy = [p for p in picked if p.get("kind") != "open"]
    open_ = [p for p in picked if p.get("kind") == "open"]
    out = [(p["candidate"], f"cluttered, detour {p.get('detour_median', 0):.2f}") for p in busy[:2]]
    rest = sorted(busy[2:], key=lambda p: -p.get("relief_m", 0))
    if rest:
        out.append((rest[0]["candidate"], f"most relief, {rest[0].get('relief_m', 0):.1f} m"))
    if open_:
        out.append((open_[0]["candidate"], f"open, {open_[0]['obstacle_share']:.0%} obstacles"))
    return out


def run_one(cand_dir: Path, out_dir: Path, extra: list[str]) -> str:
    if (out_dir / "vlm_result.html").exists():
        return f"{out_dir.name}: done before, skipped"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "run.log", "w", encoding="utf-8") as log:
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_vlm.py"), str(cand_dir), str(out_dir), *extra],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    tail = (out_dir / "run.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or [""]
    return f"{out_dir.name}: {'ok' if r.returncode == 0 else 'FAILED'} ({tail[0][:100]})"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", default="data/kart10")
    p.add_argument("--out", default="data/vlm_function")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--places", nargs="*", help="only these places (default: every scanned place)")
    p.add_argument("--dry-run", action="store_true")
    args, extra = p.parse_known_args(argv)                  # anything else goes to run_vlm.py

    data, out = ROOT / args.data, ROOT / args.out
    jobs, lines = [], []
    for scan in sorted((data / "scan").glob("*/scan.json")):
        place = scan.parent.name
        if args.places and place not in args.places:
            continue
        for cand, why in choose(scan):
            cand_dir = data / "candidates" / cand / place
            if not cand_dir.exists():
                lines.append(f"{cand}\tmissing candidate folder, left out")
                continue
            jobs.append((cand_dir, out / cand))
            lines.append(f"{cand}\t{why}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"{len(jobs)} windows from {len({c.name for c, _ in jobs})} places")
    if args.dry_run:
        return 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for msg in pool.map(lambda j: run_one(j[0], j[1], extra), jobs):
            print(msg, flush=True)

    from terrainpath.vlm_gallery import write_gallery

    print(f"gallery: {write_gallery(out, data)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
