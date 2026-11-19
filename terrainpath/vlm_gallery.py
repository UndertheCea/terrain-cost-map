"""One page of every VLM result: ``<out>/index.html`` (step 6).

Grouped by place. Each window shows its cost picture (``cost.png``, linked, not embedded, so the
page stays small; it opens from disk next to the result folders), why it was chosen (from
``selection.txt``), the number of functions used, the mean cost on free ground and on obstacles,
and how closely the cost follows the obstacle map. Each links to its ``vlm_result.html``.

    uv run python -m terrainpath.vlm_gallery data/vlm_function
"""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

from terrainpath import vlm as V

CSS = """
:root { color-scheme: light; --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --muted: #898781; --ring: rgba(11,11,11,0.10); }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --muted: #898781; --ring: rgba(255,255,255,0.10); } }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1400px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 17px; margin: 26px 0 10px; }
.sub { color: var(--ink2); margin: 0 0 8px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 14px; }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 10px; color: inherit; text-decoration: none; display: block; }
.card:hover { outline: 2px solid var(--muted); }
.card img { width: 100%; aspect-ratio: 1; display: block; border-radius: 6px; }
.name { font-weight: 600; margin-top: 6px; } .why { color: var(--ink2); font-size: 13px; }
.nums { color: var(--ink2); font-size: 13px; font-variant-numeric: tabular-nums; margin-top: 4px; }
.nums b { color: var(--ink); } .fail { color: var(--muted); font-size: 13px; }
"""


def _place(name: str) -> str:
    return name.split("_r")[0] if "_r" in name else name.rsplit("_", 1)[0]


def write_gallery(out_dir, data_dir="data/kart10") -> Path:
    out_dir, data_dir = Path(out_dir), Path(data_dir)
    why = {}
    if (out_dir / "selection.txt").exists():
        for line in (out_dir / "selection.txt").read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                k, v = line.split("\t", 1)
                why[k] = v
    folders = sorted(d for d in out_dir.iterdir() if d.is_dir() and (d / "prompt.md").exists())
    places: dict[str, list[str]] = {}
    done = 0
    for d in folders:
        name, place = d.name, _place(d.name)
        cand = data_dir / "candidates" / name / place
        head = f"<div class='name'>{escape(name)}</div><div class='why'>{escape(why.get(name, 'chosen by hand'))}</div>"
        if not (d / "vlm_result.html").exists() or not cand.exists():
            if name not in why:                             # an old folder never run: leave it out
                continue
            places.setdefault(place, []).append(f"<div class='card'>{head}<div class='fail'>no result yet; see run.log</div></div>")
            continue
        st = V.compare_stats(cand, d)
        done += 1
        places.setdefault(place, []).append(
            f"<a class='card' href='{escape(name)}/vlm_result.html'><img loading='lazy' alt='cost of {escape(name)}' "
            f"src='{escape(name)}/cost.png'>{head}<div class='nums'><b>{st['functions']}</b> functions · free ground "
            f"<b>{st['mean_off_obstacles']:.2f}</b> · obstacles {st['mean_on_obstacles']:.2f} · "
            f"r with obstacles {st['correlation_with_obstacle_share']:.2f}</div></a>")
    body = "".join(f"<h2>{escape(p)}</h2><div class='grid'>{''.join(cards)}</div>" for p, cards in sorted(places.items()))
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>VLM cost maps</title><style>{CSS}</style></head><body><main>
<h1>VLM cost maps</h1>
<p class="sub">{done} windows with a result, from {len(places)} places. Each picture is the model's cost function on one 32 m window: green 0 (safe) to red 1 (dangerous). Click one for its result page: how the terms stack up, the inputs and the model's notes. "r with obstacles" is how closely the cost follows the obstacle map, per 2 m square.</p>
{body}
</main></body></html>
"""
    path = out_dir / "index.html"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    return path


if __name__ == "__main__":
    print(write_gallery(*(sys.argv[1:] or ["data/vlm_function"])))
