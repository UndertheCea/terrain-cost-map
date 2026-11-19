"""A page that shows how the terms of a model's cost function stack up (step 6).

``write_terms_page`` writes the interactive part of ``vlm_result.html``. It shows the cost as the
sum of the terms chosen with tick boxes or a slider (terms 1 to k, in the model's order), every
term's value at the point under the pointer, and one row per term with its own map and how much
it adds on free, flat and steep ground. The page is self-contained: each term's values are
embedded as 0.1 m block means (0.2 m when there are more than 24 terms, to keep the file small)
and summed in the browser. Colours: the total uses the project's cost colours (green 0 to red 1);
a single term uses a diverging scale, red where it raises the cost and blue where it lowers it,
gray at zero, scaled to that term's own largest value.
"""
from __future__ import annotations

import base64
import json
from html import escape
from pathlib import Path

import numpy as np

from terrainpath import vlm as V
from terrainpath.viz import hillshade

TEMPLATE = Path(__file__).with_name("vlm_terms_template.html")
SCRIPT = Path(__file__).with_name("vlm_terms_template.js")
FLAT_DEG = 5.0                  # free ground under this slope counts as flat
STEEP_DEG = 8.0                 # and at or over this as steep
DIV_LIGHT = ["#104281", "#3987e5", "#f0efec", "#e34948", "#8c1c1c"]
DIV_DARK = ["#9ec5f4", "#3987e5", "#383835", "#e66767", "#f5b5b5"]


def _block_mean(a, f: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if f == 1:
        return a
    r, c = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:r, :c].reshape(r // f, f, c // f, f).mean(axis=(1, 3))


def _quantize(a: np.ndarray) -> dict:
    """``a`` as bytes 0 to 255 between its own min and max, base64."""
    lo, hi = float(a.min()), float(a.max())
    q = np.zeros(a.shape, np.uint8) if hi <= lo else np.round((a - lo) / (hi - lo) * 255).astype(np.uint8)
    return {"lo": lo, "hi": hi, "q": base64.b64encode(q.tobytes()).decode("ascii")}


def _bytes(a: np.ndarray) -> str:
    return base64.b64encode(np.asarray(a, dtype=np.uint8).tobytes()).decode("ascii")


def _lut(colors) -> list[int]:
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    cm = colormaps[colors] if isinstance(colors, str) else LinearSegmentedColormap.from_list("d", colors, N=256)
    return np.round(np.asarray(cm(np.linspace(0, 1, 256)))[:, :3] * 255).astype(int).ravel().tolist()


def term_stats(values: np.ndarray, obstacle: np.ndarray, slope: np.ndarray) -> dict:
    """One term's mean contribution on free ground, on flat and on steep free ground, and its range."""
    free = ~obstacle
    flat = free & (slope < FLAT_DEG)
    steep = free & (slope >= STEEP_DEG)

    def mean(mask):
        return float(values[mask].mean()) if mask.any() else 0.0

    return {"free": mean(free), "flat": mean(flat), "steep": mean(steep),
            "min": float(values.min()), "max": float(values.max())}


def term_label(i: int, t: dict) -> str:
    """A short name: number, function and input, and the functions under times."""
    label = f"{i + 1}. {t['fn']}({t['of']})"
    if t["times"]:
        label += " x " + " x ".join(f"{g['fn']}({g['of']})" for g in t["times"])
    return label


def page_data(spec: dict, terrain, obstacle: np.ndarray, shade: np.ndarray) -> dict:
    """Everything the page draws, at the page's resolution."""
    n = len(spec["terms"])
    f = max(1, round(max(terrain.shape) / (320 if n <= 24 else 160)))
    vals = V.term_values(spec, terrain.on_cells())
    small = {k: _block_mean(getattr(terrain, k), f) for k in ("slope", "height", "clearance")}
    terms = []
    for i, (t, v) in enumerate(zip(spec["terms"], vals)):
        terms.append({"label": term_label(i, t), "formula": V.describe_term({**t, "why": ""}),
                      "why": t["why"], "stats": term_stats(v, obstacle, terrain.slope),
                      **_quantize(_block_mean(v, f))})
    ob = _block_mean(obstacle, f) > 0.5
    return {"w": int(ob.shape[1]), "h": int(ob.shape[0]), "px_m": terrain.cell * f, "base": spec["base"],
            "terms": terms, "inputs": {k: _quantize(a) for k, a in small.items()},
            "shade": _bytes(np.round(_block_mean(shade, f) * 255)), "obstacle": _bytes(ob),
            "lut_cost": _lut(V.COST_CMAP), "div_light": _lut(DIV_LIGHT), "div_dark": _lut(DIV_DARK),
            "notes": spec["notes"], "count": V.count_functions(spec), "flat_deg": FLAT_DEG,
            "steep_deg": STEEP_DEG, "max_functions": V.MAX_FUNCTIONS}


def write_terms_page(out_dir, spec: dict, terrain, obstacle: np.ndarray, ground: np.ndarray, title: str,
                     summary: str = "", figures: str = "", name: str = "vlm_result.html") -> Path:
    """The page of how the terms stack up, interactively. ``summary`` and ``figures`` are HTML put
    above and below the interactive part (``vlm.write_result_page`` fills them)."""
    out_dir = Path(out_dir)
    g = np.where(np.isfinite(ground), ground, np.nanmin(ground))
    shade = hillshade(g, terrain.cell, 315, 45)
    data = json.dumps(page_data(spec, terrain, np.asarray(obstacle, bool), shade), separators=(",", ":"))
    data = data.replace("</", "<\\/")                      # the model's text cannot close the script
    page = TEMPLATE.read_text(encoding="utf-8").replace("__SCRIPT__", SCRIPT.read_text(encoding="utf-8"))
    page = page.replace("__SUMMARY__", summary).replace("__FIGURES__", figures)
    page = page.replace("__TITLE__", escape(title)).replace("__DATA__", data)
    path = out_dir / name
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    return path
