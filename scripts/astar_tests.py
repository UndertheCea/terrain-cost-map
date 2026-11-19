"""Test weighted A* on every VLM cost map: random queries planned with four cell costs.

Cell costs (same planner and edge rule as ``terrainpath.expert``: a move costs its length
times the mean of the two cells' costs):
  m1  raw VLM cost, nothing blocked
  m2  raw VLM cost, obstacle cells inf
  m3  1 + w * VLM cost, obstacle cells inf (the fusion form, without geometry)
  m4  as m3, and cells closer than the margin to an obstacle inf

Queries: start and goal on cells free under m4, at least ``--min-m`` apart; the random seed is
the CRC32 of the site name, so a rerun gives the same queries. Plans with
``min_cost_paths_from`` (scikit-image), one search per query and cost.

Writes ``<site>/astar_batch.png`` (the first three queries), ``<root>/astar_tests.csv`` (one
row per query and cost) and ``<root>/astar_tests.html`` (summary and every site's picture).
No network.

    uv run python scripts/astar_tests.py                     # every site under data/vlm_function
    uv run python scripts/astar_tests.py --sites UCSD_04     # some sites (the CSV holds only these)
"""
from __future__ import annotations

import argparse
import csv
import html
import sys
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CELL = 0.05
METHODS = ["m1", "m2", "m3", "m4"]
KEYS = ["site", "query", "method", "straight_m", "reached", "length_m", "detour", "cost",
        "obstacle_cells", "min_clearance_m", "mean_vlm"]


def map_dir(candidates: Path, site: str) -> Path:
    """The candidate folder holding the site's map rasters (``<candidates>/<site>/<place>``)."""
    return next(p for p in (candidates / site).iterdir() if (p / "obstacle.npy").exists())


def run_site(job):
    site, a = job
    sys.path.insert(0, str(ROOT))
    from terrainpath.expert import min_cost_paths_from

    md = map_dir(Path(a["candidates"]), site)
    vlm = np.load(Path(a["root"]) / site / "cost_vlm.npy").astype(np.float64)
    obs = np.load(md / "obstacle.npy").astype(bool)
    field = np.load(md / "field.npy")
    tight = obs | (field < a["margin"])
    costs = {"m1": vlm, "m2": np.where(obs, np.inf, vlm), "m3": np.where(obs, np.inf, 1 + a["w"] * vlm),
             "m4": np.where(tight, np.inf, 1 + a["w"] * vlm)}
    rng = np.random.default_rng(zlib.crc32(site.encode()))
    free = np.argwhere(~tight)
    rows, plots, tries = [], [], 0
    while free.size and len(rows) < a["queries"] * 4 and tries < 500:
        tries += 1
        s, g = free[rng.integers(len(free))], free[rng.integers(len(free))]
        straight = float(np.hypot(*(g - s))) * CELL
        if straight < a["min_m"]:
            continue
        q = len(rows) // 4
        paths = {}
        for m in METHODS:
            r = min_cost_paths_from(costs[m], s, [g], CELL)[0]
            row = {"site": site, "query": q, "method": m, "straight_m": round(straight, 2), "reached": 0}
            if r is not None:
                p, tot = r
                length = float(np.sum(np.hypot(*np.diff(p, axis=0).T))) * CELL
                row.update(reached=1, length_m=round(length, 2), detour=round(length / straight, 3),
                           cost=round(tot, 4), obstacle_cells=int(obs[p[:, 0], p[:, 1]].sum()),
                           min_clearance_m=round(float(np.clip(field[p[:, 0], p[:, 1]], 0, None).min()), 3),
                           mean_vlm=round(float(vlm[p[:, 0], p[:, 1]].mean()), 3))
                paths[m] = p
            rows.append(row)
        if q < 3:
            plots.append((s, g, paths, {r["method"]: r for r in rows[-4:]}))
    plot_site(Path(a["root"]) / site / "astar_batch.png", site, vlm, obs, tight, plots, a)
    return rows


def plot_site(out, site, vlm, obs, tight, plots, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    h, w = vlm.shape
    ext = [0, w * CELL, h * CELL, 0]
    style = {"m1": ("#ffb000", "-", 4.0, "1 raw VLM"),
             "m2": ("#00c8ff", "--", 2.4, "2 raw VLM, obstacles inf"),
             "m3": ("#ff2bd6", "-", 2.0, f"3 1+{a['w']:g}·VLM, obstacles inf"),
             "m4": ("#ffffff", ":", 2.0, f"4 = 3 + {a['margin']:g} m margin")}
    fig, axs = plt.subplots(1, 3, figsize=(18, 7.4), constrained_layout=True)
    for ax in axs[len(plots):]:
        ax.axis("off")
    for ax, (s, g, paths, info) in zip(axs, plots):
        ax.imshow(vlm, cmap="viridis", vmin=0, vmax=1, extent=ext)
        ax.imshow(np.ma.masked_where(~(tight & ~obs), tight), cmap=ListedColormap(["#ff9b50"]), alpha=0.35, extent=ext)
        ax.imshow(np.ma.masked_where(~obs, obs), cmap=ListedColormap(["#d62728"]), alpha=0.55, extent=ext)
        for m in METHODS:
            col, ls, lw, name = style[m]
            if m in paths:
                p = paths[m]
                ax.plot((p[:, 1] + .5) * CELL, (p[:, 0] + .5) * CELL, ls, color=col, lw=lw,
                        label=f"{name}: {info[m]['length_m']:.1f} m")
            else:
                ax.plot([], [], ls, color=col, label=f"{name}: no path")
        ax.plot([(s[1] + .5) * CELL, (g[1] + .5) * CELL], [(s[0] + .5) * CELL, (g[0] + .5) * CELL],
                ":", color="#bbbbbb", lw=1)
        ax.scatter([(s[1] + .5) * CELL], [(s[0] + .5) * CELL], s=110, c="#2ecc71", edgecolors="k", zorder=5)
        ax.scatter([(g[1] + .5) * CELL], [(g[0] + .5) * CELL], s=170, marker="*", c="#ffd400", edgecolors="k", zorder=5)
        ax.set_title(f"straight line {info['m1']['straight_m']:.1f} m")
        ax.set_xlabel("x east (m)")
        ax.set_ylabel("y south (m)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=9, ncol=2, frameon=False)
    fig.suptitle(f"{site}: weighted A* on four cost variants "
                 f"(red = obstacle, orange = within {a['margin']:g} m)", fontsize=13)
    fig.savefig(out, dpi=90)
    plt.close(fig)


def _num(r, k):
    v = r.get(k)
    return float(v) if v not in (None, "") else np.nan


def write_page(root: Path, rows: list[dict], a: dict) -> None:
    """``astar_tests.html``: the summary table and one card per site, worst raw-cost detour first."""
    kind = {}
    sel = root / "selection.txt"
    if sel.exists():
        for line in sel.read_text(encoding="utf-8").splitlines():
            p = line.split("\t")
            if len(p) >= 2:
                kind[p[0]] = p[1]
    site = defaultdict(lambda: defaultdict(list))
    for r in rows:
        site[r["site"]][r["method"]].append(r)
    zero = {s: float((np.load(root / s / "cost_vlm.npy") <= 1e-6).mean()) for s in site}

    def med(rs, k):
        v = [_num(r, k) for r in rs]
        return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan

    names = {"m1": "1 · Raw VLM", "m2": "2 · Raw VLM, obstacles blocked",
             "m3": f"3 · 1 + {a['w']:g}·VLM, obstacles blocked", "m4": f"4 · as 3, plus {a['margin']:g} m margin"}
    top = ""
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        d = [_num(r, "detour") for r in rs]
        reached = [r for r in rs if str(r["reached"]) == "1"]
        cross = 100 * np.mean([_num(r, "obstacle_cells") > 0 for r in reached]) if reached else np.nan
        cells = (f"{np.nanmedian(d):.2f}", f"{np.nanpercentile(d, 90):.2f}", f"{np.nanmax(d):.1f}", f"{cross:.0f} %",
                 sum(str(r["reached"]) == "0" for r in rs), f"{med(rs, 'min_clearance_m'):.2f} m")
        top += f"<tr><td>{names[m]}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    cards = []
    for s in sorted(site, key=lambda s: -np.nan_to_num(med(site[s]["m1"], "detour"))):
        d = [med(site[s][m], "detour") for m in METHODS]
        cr = sum(_num(r, "obstacle_cells") > 0 for r in site[s]["m1"])
        z = f" · {100 * zero[s]:.0f} % of cells cost 0" if zero[s] > 0 else ""
        bad = " bad" if d[0] > 2 else ""
        cards.append(
            f'<a class="card" href="{s}/astar_batch.png"><img loading="lazy" src="{s}/astar_batch.png" '
            f'alt="routes on {html.escape(s)}"><div class="name">{html.escape(s)}</div>'
            f'<div class="why">{html.escape(kind.get(s, ""))}{z}</div>'
            f'<div class="nums">median detour <b class="{bad}">1: {d[0]:.2f}</b> · 2: {d[1]:.2f} · '
            f'<b>3: {d[2]:.2f}</b> · 4: {d[3]:.2f}<br>method 1 crosses obstacles in {cr} of {len(site[s]["m1"])}</div></a>')
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>A* route tests</title><style>
:root {{ color-scheme: light; --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --ring:rgba(11,11,11,.10); --bad:#c0392b; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ color-scheme: dark; --page:#0d0d0d; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --ring:rgba(255,255,255,.10); --bad:#ff6b5b; }} }}
:root[data-theme="dark"] {{ color-scheme: dark; --page:#0d0d0d; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --ring:rgba(255,255,255,.10); --bad:#ff6b5b; }}
body {{ margin:0; background:var(--page); color:var(--ink); font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }}
main {{ max-width:1400px; margin:0 auto; padding:24px 16px 48px; }} h1 {{ font-size:22px; margin:0 0 4px; }}
.sub {{ color:var(--ink2); margin:0 0 8px; max-width:900px; }}
table {{ border-collapse:collapse; font-variant-numeric:tabular-nums; font-size:14px; }} td,th {{ padding:5px 12px; border-bottom:1px solid var(--ring); text-align:right; }} td:first-child,th:first-child {{ text-align:left; }}
.wrap {{ overflow-x:auto; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(420px,1fr)); gap:14px; }} @media (max-width:480px) {{ .grid {{ grid-template-columns:1fr; }} }}
.card {{ background:var(--surface); border:1px solid var(--ring); border-radius:10px; padding:10px; color:inherit; text-decoration:none; display:block; }}
.card:hover {{ outline:2px solid var(--muted); }} .card img {{ width:100%; display:block; border-radius:6px; background:#fff; }}
.name {{ font-weight:600; margin-top:6px; }} .why {{ color:var(--ink2); font-size:13px; }} .nums {{ color:var(--ink2); font-size:13px; font-variant-numeric:tabular-nums; margin-top:4px; }}
.nums b {{ color:var(--ink); }} .nums b.bad {{ color:var(--bad); }}
</style></head><body><main>
<h1>A* route tests on the VLM cost maps</h1>
<p class="sub">{len(site)} sites, {a['queries']} random queries each (start and goal at least {a['min_m']:g} m apart, both clear of obstacles by {a['margin']:g} m), every query planned with four cell costs. Same A* for all: a move costs step length × the mean of the two cells' costs. Detour = route length / straight line. Data: <code>astar_tests.csv</code>.</p>
<div class="wrap"><table><tr><th>Cell cost</th><th>Median detour</th><th>90th pct</th><th>Worst</th><th>Routes crossing an obstacle</th><th>No path</th><th>Median closest approach</th></tr>{top}</table></div>
<p class="sub">Sites are sorted by method 1's median detour, worst first. Click a card for the full picture of its first three queries.</p>
<div class="grid">{''.join(cards)}</div></main></body></html>"""
    (root / "astar_tests.html").write_text(page, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", default="data/vlm_function", help="folder of VLM results, one per site")
    p.add_argument("--candidates", default="data/kart10/candidates", help="folder of candidate map rasters")
    p.add_argument("--sites", nargs="*", help="only these sites (default: every site with cost_vlm.npy)")
    p.add_argument("--queries", type=int, default=10, help="queries per site")
    p.add_argument("--min-m", type=float, default=8.0, help="least straight-line distance of a query, metres")
    p.add_argument("--w", type=float, default=4.0, help="VLM weight in 1 + w * VLM (methods 3 and 4)")
    p.add_argument("--margin", type=float, default=0.215, help="keep-out margin of method 4, metres (half the kart width)")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    root = Path(args.root)
    sites = sorted(d.name for d in root.iterdir() if (d / "cost_vlm.npy").exists())
    if args.sites:
        sites = [s for s in sites if s in args.sites]
    a = {"root": str(root), "candidates": args.candidates, "queries": args.queries, "min_m": args.min_m,
         "w": args.w, "margin": args.margin}
    rows = []
    with Pool(args.workers) as pool:
        for i, rs in enumerate(pool.imap_unordered(run_site, [(s, a) for s in sites])):
            rows += rs
            print(f"{i + 1}/{len(sites)} {rs[0]['site'] if rs else '?'}", flush=True)
    rows.sort(key=lambda r: (r["site"], r["query"], r["method"]))
    with open(root / "astar_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KEYS)
        w.writeheader()
        w.writerows(rows)
    write_page(root, rows, a)
    print(f"{len(rows)} rows -> {root / 'astar_tests.csv'}, {root / 'astar_tests.html'}")


if __name__ == "__main__":
    main()
