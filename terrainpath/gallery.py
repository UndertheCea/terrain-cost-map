"""One page listing every scanned place and its candidate maps, for choosing sites by eye.

    uv run python -m terrainpath.gallery --override configs/kart_tenth.yaml

Reads ``<paths.data_dir>/scan/<place>/scan.json`` and the candidates it names. Writes
``<paths.data_dir>/index.html`` and a ``thumb.png`` beside each candidate's ``view3d.html``. The
page links to files by relative path, so the folder can be opened straight from disk.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from terrainpath import terrain as T
from terrainpath.view3d import LABEL_RGB, VIEW_NAME
from terrainpath.viz import hillshade

THUMB_SIDE = 320
THUMB_NAME = "thumb.png"
NOTES_NAME = "places.json"       # optional: {place: {"kind": "...", "note": "..."}}


def save_thumb(folder: Path, cell_size: float) -> Path | None:
    """A top-down picture of a candidate's labels over shaded relief, north up."""
    if not (folder / "label.npy").is_file():
        return None
    label = np.load(folder / "label.npy")
    ground = np.load(folder / "ground.npy")
    g = np.where(np.isfinite(ground), ground, np.nanmin(ground) if np.isfinite(ground).any() else 0.0)
    shade = hillshade(g, cell_size, 315, 45)
    img = np.zeros(label.shape + (3,), np.float32)
    for code, rgb in LABEL_RGB.items():
        img[label == code] = rgb
    img = np.clip(img * (0.45 + 0.75 * shade[..., None]), 0, 255).astype(np.uint8)
    out = Image.fromarray(img, "RGB").resize((THUMB_SIDE, THUMB_SIDE), Image.BOX)
    path = folder / THUMB_NAME
    out.save(path, format="PNG", optimize=True)
    return path


def collect(data_dir: Path) -> list[dict]:
    """Every scanned place under ``data_dir``, with its picked windows and where their files are."""
    notes_path = data_dir / NOTES_NAME
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.is_file() else {}
    places = []
    for meta_path in sorted((data_dir / "scan").glob("*/scan.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        name = meta["site"]
        cands = []
        for w in meta["picked"]:
            folder = data_dir / "candidates" / w["candidate"] / name
            if not (folder / VIEW_NAME).is_file():
                continue
            save_thumb(folder, meta["cell_size_m"])
            cands.append({**w, "folder": folder})
        n_pass = sum(1 for w in meta["windows"] if w["passes"])
        places.append({"name": name, "meta": meta, "candidates": cands, "n_pass": n_pass,
                       "n_windows": len(meta["windows"]), "folder": meta_path.parent,
                       "kind": notes.get(name, {}).get("kind", ""), "note": notes.get(name, {}).get("note", "")})
    return places


def _rel(path: Path, base: Path) -> str:
    return html.escape(path.relative_to(base).as_posix())


def _pct(x: float) -> str:
    return f"{x:.0%}" if x >= 0.0995 else f"{x:.1%}"


def write_gallery(data_dir, title: str = "Candidate maps") -> Path:
    """Write ``index.html`` under ``data_dir`` and return its path."""
    data_dir = Path(data_dir)
    places = collect(data_dir)
    n_c = sum(len(p["candidates"]) for p in places)
    parts = [_HEAD.replace("{title}", html.escape(title)),
             f"<header><h1>{html.escape(title)}</h1><p class='lede'>{len(places)} places, {n_c} candidate maps. "
             "Each place is a 2 km square of 1 m bare-earth elevation, classified with the kart's rules. "
             "Each candidate is one 32 m map cut from it. Click a candidate for its 3D view.</p>",
             "<nav>" + " ".join(f"<a href='#{html.escape(p['name'])}'>{html.escape(p['name'])}</a>" for p in places)
             + "</nav></header><main>"]
    for p in places:
        m, ls = p["meta"], p["meta"]["label_share"]
        rows, cols = m["grid_shape"]
        cell = m["cell_size_m"]
        parts.append(f"<section id='{html.escape(p['name'])}'><div class='head'><h2>{html.escape(p['name'])}</h2>"
                     + (f"<span class='kind'>{html.escape(p['kind'])}</span>" if p["kind"] else "") + "</div>")
        if p["note"]:
            parts.append(f"<p class='note'>{html.escape(p['note'])}</p>")
        parts.append(
            "<p class='facts'>"
            f"{cols * cell:.0f} m &times; {rows * cell:.0f} m at {m['scale_xy']:g} of real size &middot; "
            f"traversable {_pct(ls['traversable'])}, step {_pct(ls['step'])}, slope {_pct(ls['slope'])}"
            + (f", unknown {_pct(ls['unknown'])}" if ls["unknown"] else "")
            + f" &middot; {p['n_pass']} of {p['n_windows']} windows pass</p>")
        parts.append("<div class='place'>"
                     f"<a class='overview' href='{_rel(p['folder'] / 'scan_overview.png', data_dir)}'>"
                     f"<img loading='lazy' alt='Overview of {html.escape(p['name'])}' "
                     f"src='{_rel(p['folder'] / 'scan_overview.png', data_dir)}'></a><div class='cands'>")
        if not p["candidates"]:
            parts.append("<p class='note'>No window passed the scan's limits here.</p>")
        for i, c in enumerate(p["candidates"], 1):
            n, kind = c.get("pick", i), c.get("kind", "obstacles")
            if kind == "open":
                extra = f"hill {c['hill_m']:.1f} m"
            elif "detour_p90" in c:
                extra = (f"detour {c['detour_median']:.2f} median, {c['detour_p90']:.2f} at 90 % "
                         f"&middot; routes bending {_pct(c['bend_share'])}")
            else:
                extra = f"connected {_pct(c['connected_share'])}"
            parts.append(
                f"<a class='cand' href='{_rel(c['folder'] / VIEW_NAME, data_dir)}'>"
                f"<img loading='lazy' alt='Candidate {n}' src='{_rel(c['folder'] / THUMB_NAME, data_dir)}'>"
                f"<span class='cname'>{n} &middot; {'open map' if kind == 'open' else 'obstacle map'}</span>"
                f"<span class='nums'>{html.escape(c['candidate'])}<br>"
                f"kart fits {_pct(c['free_share'])} &middot; obstacles {_pct(c['obstacle_share'])}"
                f"<br>relief {c['relief_m']:.1f} m &middot; {extra}</span></a>")
        parts.append("</div></div></section>")
    parts.append("</main><footer><span class='sw' style='background:#b0cca0'></span>traversable "
                 "<span class='sw' style='background:#c81e4a'></span>step "
                 "<span class='sw' style='background:#f59e0b'></span>slope "
                 "<span class='sw' style='background:#6e6e76'></span>unknown &nbsp;&middot;&nbsp; "
                 "Thumbnails are top-down, north up.</footer></body></html>")
    path = data_dir / "index.html"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(parts))
    return path


_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root { --bg:#f4f5f2; --panel:#fff; --ink:#1c211c; --muted:#5b655b; --line:#d9ddd5; --accent:#2f6b4f; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#141714; --panel:#1d221d; --ink:#e8ece6; --muted:#9aa59a; --line:#2f362f; --accent:#7fc7a2; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
header, main, footer { max-width: 1500px; margin: 0 auto; padding: 0 16px; }
header { padding-top: 20px; }
h1 { font-size: 22px; margin: 0 0 6px; letter-spacing: -0.01em; }
.lede { color: var(--muted); max-width: 72ch; margin: 0 0 12px; }
nav { display: flex; flex-wrap: wrap; gap: 6px; padding-bottom: 8px; }
nav a { padding: 4px 10px; border: 1px solid var(--line); border-radius: 999px; color: var(--ink); text-decoration: none; font-size: 12.5px; }
nav a:hover { border-color: var(--accent); color: var(--accent); }
section { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 16px; margin: 16px 0; }
.head { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
h2 { font-size: 17px; margin: 0; }
.kind { color: var(--accent); font-size: 12.5px; font-weight: 600; }
.facts, .note { color: var(--muted); font-size: 12.5px; margin: 4px 0 12px; }
.place { display: grid; grid-template-columns: minmax(260px, 520px) 1fr; gap: 16px; align-items: start; }
.overview img { width: 100%; border-radius: 8px; border: 1px solid var(--line); display: block; }
.cands { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; }
.cand { display: block; color: var(--ink); text-decoration: none; border: 1px solid var(--line); border-radius: 10px; padding: 8px; }
.cand:hover { border-color: var(--accent); }
.cand img { width: 100%; aspect-ratio: 1; border-radius: 6px; display: block; }
.cname { display: block; font-weight: 600; margin-top: 6px; font-size: 13px; overflow-wrap: anywhere; }
.nums { display: block; color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
footer { color: var(--muted); font-size: 12.5px; padding-bottom: 28px; }
.sw { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin: 0 4px 0 10px; vertical-align: -1px; }
@media (max-width: 820px) { .place { grid-template-columns: 1fr; } }
</style></head><body>"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m terrainpath.gallery", description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--override", default=None)
    args = p.parse_args(argv)
    from terrainpath.config import load_config

    cfg = load_config(args.config, args.override)
    print(write_gallery(cfg.paths.data_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
