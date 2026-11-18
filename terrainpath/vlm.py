"""A model's traversal cost for one candidate map, written as a function of position, from two
pictures: the ground height and the obstacles.

Step 6 of the pipeline (progress.md). The model is shown only two images of the map, both north up
with the same grid over them, labelled in metres. It answers with a cost function rather than a
table of numbers: ``cost(x, y) = clamp(base + sum of terms, 0, 1)``, where each term is a weight
times a simple function from a fixed library (``FUNCTIONS``: Gaussian, anisotropic RBF, logistic,
ReLU, step, piecewise and so on) of the position or of a terrain quantity at that position (slope,
height, clearance), optionally multiplied by more such functions. The function can be evaluated at
any point (``cost_at``); the planner gets it on the map's cells (``cost_raster``). Nothing here calls
a model: ``make_inputs`` writes the images and the prompt, someone gives them to the model, and
``ingest`` reads its reply back.

    uv run python -m terrainpath.vlm inputs data/kart10/candidates/UCSD_04/UCSD data/vlm_function/UCSD_04
    uv run python -m terrainpath.vlm ingest data/kart10/candidates/UCSD_04/UCSD data/vlm_function/UCSD_04 reply.txt

Files under the output folder: ``height.png`` and ``obstacle.png`` (what the model sees),
``prompt.md`` (exactly what it is told), ``reply.txt`` (its answer as received), ``cost.png`` (the
cost picture: the function evaluated at every 0.05 m cell, one pixel per cell), ``vlm_result.html``
(a self-contained page with the inputs, the cost picture, the number of functions used and the
model's notes), ``cost_vlm.npy`` (the same values as float32 0 to 1, loadable by ``FileSemantics``
for the planner) and ``view3d_vlm.html`` (the 3D page with the cost as a layer). The function itself
is not written out as a file; it is in ``reply.txt`` as the model gave it.

The cost picture has one pixel per map cell because slope, height and clearance exist only at the
cells: a finer picture would interpolate, and a coarser one would blur banks 0.2 m wide.

Folders made with the first prompt (``data/vlm/``, 2026-11-17) hold ``cost_grid.json`` instead: a
16 x 16 grid of ratings. That form is replaced; ``compare_stats`` and ``save_comparison`` still read
those folders, since they work from ``cost_vlm.npy``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from terrainpath import terrain as T
from terrainpath.config import KartCfg, TerrainCfg
from terrainpath.viz import hillshade

GRID = 16                       # grid lines a side (every 2 m on a 32 m map)
LABEL_EVERY = 2                 # a metre label on every second grid line
PANEL_PX = 1024                 # side of the map in the input images
GRID_RGBA = (0.15, 0.55, 1.0, 0.75)
COST_CMAP = "RdYlGn_r"
MAX_FUNCTIONS = 100             # functions in one answer, counting those under "times"
BIG = 1e6                       # each factor is clipped to +-BIG, so 0 x a huge value stays finite

INPUTS = ("x", "y", "slope", "height", "clearance")


# --- The function library -------------------------------------------------------------------------

@dataclass(frozen=True)
class Fn:
    """One function of the library. ``form`` is "xy" for a shape placed on the map (evaluated on the
    position) or "value" for a function of one input's value ``u``."""

    name: str
    form: str
    params: tuple[str, ...]                  # required numbers (or the lists bumps, points)
    formula: str                             # as the prompt states it
    suits: str                               # what it is for, as the prompt states it
    f: Callable
    optional: dict = field(default_factory=dict)   # name -> default; None: may be left out
    positive: tuple[str, ...] = ()           # numbers that must be above 0
    param_text: str = ""                     # parameters as the prompt lists them

    def prompt_params(self) -> str:
        if self.param_text:
            return self.param_text
        opt = [f"{k} (default {v:g})" for k, v in self.optional.items()]
        return ", ".join(list(self.params) + opt)


def _r2(x, y, x0, y0):
    return (x - x0) ** 2 + (y - y0) ** 2


def _gaussian_xy(x, y, d):
    return np.exp(-_r2(x, y, d["x0"], d["y0"]) / (2 * d["sigma"] ** 2))


def _mixture(x, y, d):
    out = np.zeros(np.broadcast(x, y).shape)
    for b in d["bumps"]:
        out = out + b["a"] * np.exp(-_r2(x, y, b["x0"], b["y0"]) / (2 * b["sigma"] ** 2))
    return out


def _anisotropic(x, y, d):
    th = math.radians(d["bearing"])
    ae, as_ = math.sin(th), -math.cos(th)    # unit vector along the axis, in (east, south)
    dx, dy = x - d["x0"], y - d["y0"]
    s = dx * ae + dy * as_                   # along the axis
    t = -dx * as_ + dy * ae                  # across it
    return np.exp(-0.5 * ((s / d["along"]) ** 2 + (t / d["across"]) ** 2))


def _logistic(u, d):
    from scipy.special import expit

    return expit((u - d["at"]) / d["width"])


def _step(u, d):
    lo = d.get("from", -np.inf)
    hi = d.get("to", np.inf)
    return ((u >= lo) & (u < hi)).astype(np.float64)


def _piecewise(u, d):
    pts = np.asarray(d["points"], dtype=np.float64)
    return np.interp(u, pts[:, 0], pts[:, 1])


# In the order of the library the user gave (2026-11-17), with the Gaussian in both its forms.
_LIBRARY = [
    Fn("gaussian", "xy", ("x0", "y0", "sigma"),
       "exp(-d^2 / (2 sigma^2)), d = distance from (x0, y0)",
       "one local patch of bad ground", _gaussian_xy, positive=("sigma",)),
    Fn("gaussian_mixture", "xy", ("bumps",),
       "sum over bumps of a * exp(-d^2 / (2 sigma^2)), d = distance from that bump's (x0, y0)",
       "several patches", _mixture,
       param_text='bumps: a list of {"x0", "y0", "sigma", "a"}'),
    Fn("anisotropic_rbf", "xy", ("x0", "y0", "bearing", "along", "across"),
       "exp(-(s^2 / (2 along^2) + t^2 / (2 across^2))), s and t = distance from (x0, y0) along and "
       "across an axis at bearing degrees clockwise from north (0 runs north-south, 90 east-west)",
       "a ridge, bank, gully or other long strip", _anisotropic, positive=("along", "across")),
    Fn("gaussian", "value", ("at", "width"),
       "exp(-(u - at)^2 / (2 width^2))",
       "a band of one input around a value",
       lambda u, d: np.exp(-0.5 * ((u - d["at"]) / d["width"]) ** 2), positive=("width",)),
    Fn("exponential", "value", ("scale",),
       "exp(-u / scale)",
       "cost that dies away fast, e.g. with distance from black",
       lambda u, d: np.exp(-np.maximum(u, 0.0) / d["scale"]), positive=("scale",)),
    Fn("inverse_distance", "value", ("scale",),
       "(scale / (u + scale))^power",
       "a penalty that climbs sharply close in (clearance)",
       lambda u, d: (d["scale"] / (np.maximum(u, 0.0) + d["scale"])) ** d["power"],
       optional={"power": 1.0}, positive=("scale", "power")),
    Fn("logistic", "value", ("at", "width"),
       "1 / (1 + exp(-(u - at) / width)); a negative width makes it fall. Also accepted as sigmoid",
       "a smooth threshold; turning a quantity into a degree of danger", _logistic),
    Fn("relu", "value", ("at",),
       "max(0, u - at)",
       "a penalty above a safe value, e.g. a safe slope",
       lambda u, d: np.maximum(0.0, u - d["at"])),
    Fn("hinge", "value", ("at",),
       "max(0, at - u)",
       "a penalty below a needed value, e.g. too little clearance",
       lambda u, d: np.maximum(0.0, d["at"] - u)),
    Fn("softplus", "value", ("at", "width"),
       "width * ln(1 + exp((u - at) / width))",
       "a smooth relu",
       lambda u, d: d["width"] * np.logaddexp(0.0, (u - d["at"]) / d["width"]), positive=("width",)),
    Fn("tanh", "value", ("at", "scale"),
       "tanh(max(0, u - at) / scale)",
       "a penalty that rises past at, then levels off at 1",
       lambda u, d: np.tanh(np.maximum(0.0, u - d["at"]) / d["scale"]), positive=("scale",)),
    Fn("step", "value", (),
       "1 where from <= u < to, else 0",
       "an abrupt switch: a hard edge, such as the brow of a hill", _step,
       optional={"from": None, "to": None}, param_text="from, to (either may be left out)"),
    Fn("clamp", "value", ("lo", "hi"),
       "0 at or below lo, 1 at or above hi, straight between",
       "a ramp held between bounds",
       lambda u, d: np.clip((u - d["lo"]) / (d["hi"] - d["lo"]), 0.0, 1.0)),
    Fn("quadratic", "value", ("scale",),
       "((u - at) / scale)^2",
       "a penalty that grows fast for large values (big slopes)",
       lambda u, d: ((u - d["at"]) / d["scale"]) ** 2, optional={"at": 0.0}, positive=("scale",)),
    Fn("power", "value", ("scale", "p"),
       "(max(0, u - at) / scale)^p",
       "growth of a chosen strength",
       lambda u, d: (np.maximum(0.0, u - d["at"]) / d["scale"]) ** d["p"],
       optional={"at": 0.0}, positive=("scale", "p")),
    Fn("absolute", "value", ("at", "scale"),
       "abs(u - at) / scale",
       "distance from an ideal value",
       lambda u, d: np.abs(u - d["at"]) / d["scale"], positive=("scale",)),
    Fn("logarithmic", "value", ("scale",),
       "ln(1 + max(0, u - at) / scale)",
       "growth that slows down",
       lambda u, d: np.log1p(np.maximum(0.0, u - d["at"]) / d["scale"]),
       optional={"at": 0.0}, positive=("scale",)),
    Fn("piecewise", "value", ("points",),
       "straight lines through the points, flat beyond the first and last; for a sudden jump put two "
       "points close together",
       "several levels or bands", _piecewise,
       param_text="points: a list of [u, value] pairs, u increasing"),
]
FUNCTIONS: dict[tuple[str, str], Fn] = {(fn.name, fn.form): fn for fn in _LIBRARY}
ALIASES = {"sigmoid": "logistic"}
NAMES = tuple(dict.fromkeys(fn.name for fn in _LIBRARY))


def function_table() -> str:
    """The library as the prompt's markdown table."""
    rows = ["| fn | of | parameters | value | suits |", "| --- | --- | --- | --- | --- |"]
    for fn in _LIBRARY:
        of = "xy" if fn.form == "xy" else "slope, height, clearance, x or y"
        rows.append(f"| {fn.name} | {of} | {fn.prompt_params()} | {fn.formula} | {fn.suits} |")
    return "\n".join(rows)


# --- The prompt -----------------------------------------------------------------------------------

PROMPT = """You are judging terrain for a small wheeled ground robot, {width:g} m wide and {length:g} m long.

You have two images of the same {side:g} m x {side:g} m square of ground, north up, with the same grid over both, a line every {sq:g} m. Positions are in metres from the north-west (top-left) corner: x runs east and is labelled along the top; y runs south and is labelled down the left side. Both go from 0 to {side:g}.

- {height}: ground height, coloured by the scale beside it (metres above the lowest point), with shading lit from the north-west.
- {obstacle}: black where the robot cannot drive at all (a height step over {step_cm:g} cm, ground steeper than {slope_deg:.0f} degrees); white where it can.

Using only these two images, write the cost of driving over this ground as a function cost(x, y), from 0 (easy, safe ground) to 1 (dangerous or nearly impassable). A path planner will evaluate your function wherever it needs to and will avoid high values, so the shortest path need not be the one it takes. The planner never drives onto black cells, so what matters is how your function ranks the white ground. Do not open or search for any other file.

Cost follows how hard the ground is to drive at each point, not how high it is. Steep ground is costly, but the top of a hill, ridge or plateau is often flat, and there the cost can drop suddenly once the robot is over the brow. Do not make a whole hill costly because it stands high: let the cost follow the steepness and roughness you see.

Build cost(x, y) from the functions below:

    cost(x, y) = clamp(base + sum over terms of weight * f(input) * g(input) * ..., 0, 1)

Each term is a weight (negative to make ground cheaper) times one function of one input, optionally multiplied by more functions listed under "times", which confine the term, for instance to one area or one band of height. You may use the same function as many times as you like, each time with its own parameters: for example one gaussian for each patch of bad ground. Use at most {max_fn} functions in all, counting each one under "times"; fewer is fine.

Inputs, which the planner measures at (x, y) from the same ground the height image shows:

- xy: the position itself, for the shapes placed on the map (gaussian with x0 and y0, gaussian_mixture, anisotropic_rbf).
- x, y: metres east and metres south, as above.
- slope: steepness of the ground in degrees (0 is flat; black where over {slope_deg:.0f}).
- height: metres above the lowest point, as on the colour scale.
- clearance: metres to the nearest black cell (0 on black, at most {cap:g}).

Functions (u is the input's value at the point):

{table}

Reply with one JSON object and nothing else:
{{"base": <number>,
 "terms": [
  {{"weight": <number>, "fn": "<function>", "of": "<input>", <its parameters, as "name": number>, "times": [<optional: more functions, each {{"fn": ..., "of": ..., <its parameters>}}>], "why": "<a few words on what this term is for>"}},
  ...
 ],
 "notes": "two or three sentences on what drove your function"}}
Every parameter is a number, except bumps and points, which are lists as described above.
"""


def _terrain_limits(meta: dict) -> dict:
    """The kart's limits the obstacle map was made with, from a candidate's metadata."""
    tc = TerrainCfg()
    got = meta.get("config", {}).get("terrain", {}) or {}
    return {"width": float(got.get("robot_width_m", tc.robot_width_m)),
            "step_cm": round(100.0 * float(got.get("max_step_m", tc.max_step_m)), 6),
            "slope_deg": math.degrees(float(got.get("max_slope_rad", tc.max_slope_rad))),
            "cap": float(got.get("field_cap_m", tc.field_cap_m))}


# --- The images -----------------------------------------------------------------------------------

def _grid_axes(ax, side_m: float, n: int = GRID):
    """Grid lines every ``side_m / n`` metres, labelled in metres: x east along the top, y south
    down the left."""
    sq = side_m / n
    for k in range(n + 1):
        ax.axhline(k * sq, color=GRID_RGBA, lw=0.8)
        ax.axvline(k * sq, color=GRID_RGBA, lw=0.8)
    ax.set_xlim(0, side_m)
    ax.set_ylim(side_m, 0)
    ticks = [k * sq for k in range(0, n + 1, LABEL_EVERY)]
    labels = [f"{t:g}" for t in np.round(ticks, 6)]
    ax.set_xticks(ticks, labels, fontsize=9)
    ax.set_yticks(ticks, labels, fontsize=9)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("x, metres east", fontsize=9)
    ax.set_ylabel("y, metres south", fontsize=9)
    ax.tick_params(length=3)


def render_inputs(ground: np.ndarray, obstacle: np.ndarray, cell_size: float, out_dir, n: int = GRID) -> dict:
    """Write ``height.png`` and ``obstacle.png``. Returns the side in metres and the height range."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    side = ground.shape[1] * cell_size
    g = np.where(np.isfinite(ground), ground, np.nanmin(ground))
    g = g - g.min()
    top = float(g.max()) if g.max() > 0 else 1.0
    shade = hillshade(g, cell_size, 315, 45)
    rgb = np.asarray(colormaps["terrain"](0.05 + 0.85 * g / top))[..., :3] * (0.55 + 0.45 * shade[..., None])
    ext = (0, side, side, 0)
    dpi = 100
    panel = PANEL_PX / dpi
    left, bottom, top_in = 0.8, 0.15, 0.7          # inches round the map for the labels
    h = panel + bottom + top_in

    w = panel + left + 1.6
    fig = plt.figure(figsize=(w, h), dpi=dpi)
    ax = fig.add_axes([left / w, bottom / h, panel / w, panel / h])
    ax.imshow(np.clip(rgb, 0, 1), extent=ext, interpolation="bilinear")
    _grid_axes(ax, side, n)
    cax = fig.add_axes([(left + panel + 0.35) / w, 0.1, 0.25 / w, 0.75])
    fig.colorbar(ScalarMappable(Normalize(0, top), colormaps["terrain"]), cax=cax,
                 values=np.linspace(0, top, 64), label="height, m")
    fig.savefig(out_dir / "height.png", format="png", metadata={"Software": None})
    plt.close(fig)

    w = panel + left + 0.3
    fig = plt.figure(figsize=(w, h), dpi=dpi)
    ax = fig.add_axes([left / w, bottom / h, panel / w, panel / h])
    ax.imshow(np.where(obstacle, 0.0, 1.0), extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    _grid_axes(ax, side, n)
    fig.savefig(out_dir / "obstacle.png", format="png", metadata={"Software": None})
    plt.close(fig)
    return {"side_m": float(side), "height_range_m": float(top)}


def make_inputs(candidate_folder, out_dir, given_dir=None, n: int = GRID, length_m: float | None = None) -> str:
    """Write the two images and ``prompt.md``; return the prompt. ``given_dir`` is where the model
    will find the images, when they are copied somewhere neutral first (default: ``out_dir``).
    ``length_m`` is the robot's length the prompt states (default ``kart.length_m``)."""
    cand, out_dir = Path(candidate_folder), Path(out_dir)
    meta = json.loads((cand / "terrain.meta.json").read_text(encoding="utf-8"))
    cell = float(meta["config"]["grid.cell_size_m"])
    info = render_inputs(np.load(cand / "ground.npy"), np.load(cand / "obstacle.npy"), cell, out_dir, n)
    where = Path(given_dir) if given_dir is not None else out_dir
    prompt = PROMPT.format(side=round(info["side_m"], 6), sq=round(info["side_m"] / n, 6),
                           length=KartCfg().length_m if length_m is None else float(length_m),
                           table=function_table(), max_fn=MAX_FUNCTIONS, height=(where / "height.png").as_posix(),
                           obstacle=(where / "obstacle.png").as_posix(), **_terrain_limits(meta))
    with open(out_dir / "prompt.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(prompt)
    return prompt


# --- Reading the reply ----------------------------------------------------------------------------

def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _number(v, where: str) -> float:
    if not _is_number(v):
        raise ValueError(f"{where} must be a number, got {v!r}")
    return float(v)


def _check_factor(d, where: str, is_term: bool) -> dict:
    """One function of a term, checked against the library; returns it with defaults filled in."""
    if not isinstance(d, dict):
        raise ValueError(f"{where} must be an object, got {d!r}")
    name = str(d.get("fn", "")).strip().lower()
    name = ALIASES.get(name, name)
    if name not in NAMES:
        raise ValueError(f"{where}: unknown function {d.get('fn')!r}; the library has {', '.join(NAMES)}")
    of = d.get("of", "xy" if (name, "value") not in FUNCTIONS else None)
    if of is None:
        raise ValueError(f"{where}: {name} needs \"of\"")
    form = "xy" if of == "xy" else "value"
    if (name, form) not in FUNCTIONS:
        takes = "xy" if (name, "xy") in FUNCTIONS else "one of " + ", ".join(INPUTS)
        raise ValueError(f"{where}: {name} takes of {takes}, got {of!r}")
    if form == "value" and of not in INPUTS:
        raise ValueError(f"{where}: unknown input {of!r}; inputs are xy, {', '.join(INPUTS)}")
    fn = FUNCTIONS[(name, form)]
    allowed = {"fn", "of", *fn.params, *fn.optional} | ({"weight", "why", "times"} if is_term else set())
    extra = sorted(set(d) - allowed)
    if extra:
        raise ValueError(f"{where}: {name} does not take {', '.join(extra)} "
                         f"(it takes {fn.prompt_params() or 'no parameters'})")
    out = {"fn": name, "of": of}
    for k in fn.params:
        if k not in d:
            raise ValueError(f"{where}: {name} needs {k}")
        if k not in ("bumps", "points"):
            out[k] = _number(d[k], f"{where}: {k}")
    for k, default in fn.optional.items():
        if k in d:
            out[k] = _number(d[k], f"{where}: {k}")
        elif default is not None:
            out[k] = float(default)
    for k in fn.positive:
        if out[k] <= 0:
            raise ValueError(f"{where}: {k} must be above 0, got {out[k]:g}")
    if name == "logistic" and out["width"] == 0:
        raise ValueError(f"{where}: width must not be 0")
    if name == "step":
        if "from" not in out and "to" not in out:
            raise ValueError(f"{where}: step needs from, to or both")
        if "from" in out and "to" in out and out["from"] >= out["to"]:
            raise ValueError(f"{where}: from must be below to")
    if name == "clamp" and out["hi"] <= out["lo"]:
        raise ValueError(f"{where}: hi must be above lo")
    if name == "gaussian_mixture":
        bumps = d["bumps"]
        if not isinstance(bumps, list) or not bumps:
            raise ValueError(f"{where}: bumps must be a non-empty list")
        out["bumps"] = []
        for i, b in enumerate(bumps):
            if not isinstance(b, dict) or sorted(b) != ["a", "sigma", "x0", "y0"]:
                raise ValueError(f"{where}: bump {i + 1} must hold exactly x0, y0, sigma and a")
            bb = {k: _number(b[k], f"{where}: bump {i + 1} {k}") for k in ("x0", "y0", "sigma", "a")}
            if bb["sigma"] <= 0:
                raise ValueError(f"{where}: bump {i + 1} sigma must be above 0")
            out["bumps"].append(bb)
    if name == "piecewise":
        pts = d["points"]
        if (not isinstance(pts, list) or len(pts) < 2
                or not all(isinstance(p, list) and len(p) == 2 and all(_is_number(v) for v in p) for p in pts)):
            raise ValueError(f"{where}: points must be a list of at least two [u, value] pairs of numbers")
        us = [p[0] for p in pts]
        if any(b <= a for a, b in zip(us, us[1:])):
            raise ValueError(f"{where}: the points' u must increase")
        out["points"] = [[float(u), float(c)] for u, c in pts]
    return out


def spec_from_dict(obj) -> dict:
    """A cost function from its JSON form (a reply's object, or a saved ``cost_function.json``),
    checked against the library: ``{"base", "terms", "notes"}`` with defaults filled in."""
    if not isinstance(obj, dict):
        raise ValueError("the reply's JSON must be an object")
    base = _number(obj.get("base", 0.0), "base")
    terms = obj.get("terms")
    if not isinstance(terms, list) or not terms:
        raise ValueError("terms must be a non-empty list")
    out = []
    for i, t in enumerate(terms):
        where = f"term {i + 1}"
        term = _check_factor(t, where, is_term=True)
        weight = _number(t.get("weight"), f"{where}: weight")
        times = t.get("times", [])
        if not isinstance(times, list):
            raise ValueError(f"{where}: times must be a list")
        out.append({"weight": weight, **term,
                    "times": [_check_factor(g, f"{where}, times {k + 1}", is_term=False) for k, g in enumerate(times)],
                    "why": str(t.get("why", ""))})
    spec = {"base": base, "terms": out, "notes": str(obj.get("notes", ""))}
    n = count_functions(spec)["functions"]
    if n > MAX_FUNCTIONS:
        raise ValueError(f"{n} functions; at most {MAX_FUNCTIONS}, counting those under times")
    return spec


def count_functions(spec: dict) -> dict:
    """How many functions an answer uses: in all (each term's own and each under "times"), the
    number of terms, and how often each function of the library appears, most used first."""
    from collections import Counter

    names = Counter(f["fn"] for t in spec["terms"] for f in [t, *t["times"]])
    return {"functions": sum(names.values()), "terms": len(spec["terms"]),
            "by_name": dict(sorted(names.items(), key=lambda kv: (-kv[1], kv[0])))}


def parse_reply(text: str) -> dict:
    """The cost function from a reply holding one JSON object (text around it is ignored)."""
    m = re.search(r"\{.*\}", text, re.S)
    if m is None:
        raise ValueError("no JSON object in the reply")
    return spec_from_dict(json.loads(m.group(0)))


# --- Evaluating the function ----------------------------------------------------------------------

@dataclass
class TerrainInputs:
    """The terrain inputs a cost function may use, on the map's cells (row 0 north, column 0 west):
    slope in degrees, height above the lowest point, clearance to the nearest obstacle cell."""

    cell: float
    slope: np.ndarray
    height: np.ndarray
    clearance: np.ndarray

    @classmethod
    def from_arrays(cls, ground, slope_x, slope_y, field, cell) -> "TerrainInputs":
        """Unknown ground takes the lowest height and slope 0, and clearance is 0 on obstacle
        cells; those cells are obstacles, which the planner never enters."""
        g = np.where(np.isfinite(ground), ground, np.nanmin(ground)).astype(np.float64)
        slope = np.nan_to_num(T.slope_deg(slope_x, slope_y).astype(np.float64), nan=0.0)
        clear = np.clip(np.nan_to_num(np.asarray(field, dtype=np.float64), nan=0.0), 0.0, None)
        return cls(float(cell), slope, g - g.min(), clear)

    @classmethod
    def from_folder(cls, folder) -> "TerrainInputs":
        folder = Path(folder)
        meta = json.loads((folder / "terrain.meta.json").read_text(encoding="utf-8"))
        arrs = [np.load(folder / f"{n}.npy") for n in ("ground", "slope_x", "slope_y", "field")]
        return cls.from_arrays(*arrs, float(meta["config"]["grid.cell_size_m"]))

    @property
    def shape(self) -> tuple:
        return self.slope.shape

    def on_cells(self) -> dict:
        """Every input at every cell centre."""
        rows, cols = self.shape
        y, x = np.meshgrid((np.arange(rows) + 0.5) * self.cell, (np.arange(cols) + 0.5) * self.cell, indexing="ij")
        return {"x": x, "y": y, "slope": self.slope, "height": self.height, "clearance": self.clearance}

    def at(self, x, y) -> dict:
        """Every input at points (x metres east, y metres south), bilinear between cell centres and
        held at the edge value beyond the outer centres."""
        from scipy.ndimage import map_coordinates

        x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        coords = np.stack([y.ravel() / self.cell - 0.5, x.ravel() / self.cell - 0.5])
        out = {"x": x, "y": y}
        for name in ("slope", "height", "clearance"):
            out[name] = map_coordinates(getattr(self, name), coords, order=1, mode="nearest").reshape(x.shape)
        return out


def _factor_value(d: dict, v: dict) -> np.ndarray:
    fn = FUNCTIONS[(d["fn"], "xy" if d["of"] == "xy" else "value")]
    out = fn.f(v["x"], v["y"], d) if fn.form == "xy" else fn.f(v[d["of"]], d)
    return np.clip(np.nan_to_num(np.asarray(out, dtype=np.float64), nan=0.0, posinf=BIG, neginf=-BIG), -BIG, BIG)


def term_values(spec: dict, values: dict) -> list[np.ndarray]:
    """Each term's own contribution (weight included, before the sum and the clamp)."""
    out = []
    for t in spec["terms"]:
        val = t["weight"] * _factor_value(t, values)
        for g in t["times"]:
            val = val * _factor_value(g, values)
        out.append(val)
    return out


def evaluate(spec: dict, values: dict) -> np.ndarray:
    """The cost at the points whose inputs are ``values`` (``TerrainInputs.on_cells`` or ``.at``)."""
    total = np.full(np.shape(values["x"]), spec["base"], dtype=np.float64)
    for val in term_values(spec, values):
        total = total + val
    return np.clip(total, 0.0, 1.0)


def cost_at(spec: dict, terrain: TerrainInputs, x, y) -> np.ndarray:
    """The cost at any points (x metres east, y metres south of the north-west corner)."""
    return evaluate(spec, terrain.at(x, y))


def cost_raster(spec: dict, terrain: TerrainInputs) -> np.ndarray:
    """The cost at every cell centre, float32 in 0 to 1: what ``FileSemantics`` loads."""
    return evaluate(spec, terrain.on_cells()).astype(np.float32)


def describe_factor(d: dict) -> str:
    if d["fn"] == "gaussian_mixture":
        args = f"{len(d['bumps'])} bumps"
    elif d["fn"] == "piecewise":
        args = " ".join(f"({u:g}, {c:g})" for u, c in d["points"])
    else:
        fn = FUNCTIONS[(d["fn"], "xy" if d["of"] == "xy" else "value")]
        args = ", ".join(f"{k} {d[k]:g}" for k in (*fn.params, *fn.optional) if k in d)
    return f"{d['fn']}({d['of']}; {args})"


def describe_term(t: dict) -> str:
    text = f"{t['weight']:+g} x " + " x ".join(describe_factor(f) for f in [t, *t["times"]])
    return text + (f": {t['why']}" if t["why"] else "")


# --- Writing the result ---------------------------------------------------------------------------

def save_cost_png(cost: np.ndarray, path) -> Path:
    """The cost picture: one pixel per cell, north up, coloured green (0, safe) to red (1)."""
    from matplotlib import colormaps
    from PIL import Image

    rgb = np.round(np.asarray(colormaps[COST_CMAP](np.clip(cost, 0, 1)))[..., :3] * 255).astype(np.uint8)
    path = Path(path)
    Image.fromarray(rgb).save(path, format="PNG")
    return path


def _cost_panels_png(cand: Path, cost: np.ndarray, cell: float) -> bytes:
    """Two panels for the result page: the cost with metre axes and a colour bar, and the cost
    over the shaded relief with obstacle cells dark."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps

    ground = np.load(cand / "ground.npy")
    obstacle = np.load(cand / "obstacle.npy")
    side = ground.shape[1] * cell
    g = np.where(np.isfinite(ground), ground, np.nanmin(ground))
    shade = hillshade(g, cell, 315, 45)
    fig, axes = plt.subplots(1, 2, figsize=(17, 8.6), dpi=100)
    im = axes[0].imshow(cost, cmap=COST_CMAP, vmin=0, vmax=1, extent=(0, side, side, 0), interpolation="nearest")
    _grid_axes(axes[0], side)
    axes[0].set_title("Cost (0 safe, 1 dangerous)", fontsize=12, pad=30)
    fig.colorbar(im, ax=axes[0], fraction=0.045, pad=0.03, label="cost")
    rgb = np.asarray(colormaps[COST_CMAP](cost))[..., :3] * (0.55 + 0.45 * shade[..., None])
    rgb[obstacle] = (0.1, 0.1, 0.1)
    axes[1].imshow(np.clip(rgb, 0, 1), extent=(0, side, side, 0), interpolation="nearest")
    _grid_axes(axes[1], side)
    axes[1].set_title("Cost over the relief, obstacle cells dark", fontsize=12, pad=30)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()


def _data_uri(png: bytes) -> str:
    import base64

    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


RESULT_CSS = """
:root { --bg: #ffffff; --fg: #1d1d1f; --muted: #5b5b66; --line: #d9d9e0; --chip: #f1f1f5; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #16161a; --fg: #ececf1; --muted: #a0a0ad; --line: #34343c; --chip: #24242b; }
}
body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.5 system-ui, sans-serif; }
main { max-width: 1400px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 17px; margin: 28px 0 8px; }
.sub { color: var(--muted); margin: 0 0 16px; }
.stats { display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0; }
.stat { background: var(--chip); border-radius: 10px; padding: 10px 14px; min-width: 150px; }
.stat b { display: block; font-size: 24px; } .stat span { color: var(--muted); font-size: 13px; }
.row { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
figure { margin: 0; } figcaption { color: var(--muted); font-size: 13px; margin-top: 4px; }
img { width: 100%; height: auto; border: 1px solid var(--line); border-radius: 6px; background: #fff; }
.tally span { display: inline-block; background: var(--chip); border-radius: 999px; padding: 2px 10px; margin: 2px; font-size: 13px; }
ol { padding-left: 22px; } li { margin: 3px 0; font-family: ui-monospace, Consolas, monospace; font-size: 13px; }
a { color: inherit; }
"""


def write_result_page(cand: Path, out_dir: Path, spec: dict, cost: np.ndarray, cell: float, title: str,
                      run_info: dict | None = None) -> Path:
    """``vlm_result.html``: one self-contained page (images embedded) with the inputs, the cost
    picture, the number of functions the answer used, the model's notes and its terms in words."""
    from html import escape

    obstacle = np.load(cand / "obstacle.npy")
    count = count_functions(spec)
    on = float(cost[obstacle].mean()) if obstacle.any() else float("nan")
    off = float(cost[~obstacle].mean())
    rows, cols = cost.shape
    stats = [(str(count["functions"]), f"functions used, of at most {MAX_FUNCTIONS}"),
             (str(count["terms"]), "terms"),
             (f"{off:.2f}", "mean cost on free ground"),
             (f"{on:.2f}", "mean cost on obstacle cells")]
    tally = "".join(f"<span>{escape(k)} &times; {v}</span>" for k, v in count["by_name"].items())
    run = ""
    if run_info:
        run = "<p class='sub'>" + escape(" · ".join(f"{k}: {v}" for k, v in run_info.items())) + "</p>"
    terms = "".join(f"<li>{escape(describe_term(t))}</li>" for t in spec["terms"])
    inputs = "".join(
        f"<figure><img alt='{cap}' src='{_data_uri((out_dir / name).read_bytes())}'><figcaption>{cap}</figcaption></figure>"
        for name, cap in (("height.png", "Input: height"), ("obstacle.png", "Input: obstacles")))
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{RESULT_CSS}</style></head>
<body><main>
<h1>{escape(title)}</h1>
<p class="sub">The model saw only the two input images and wrote the cost as a function of position. The cost picture is that function evaluated at every {cell:g} m cell ({cols} x {rows} pixels).</p>
{run}
<div class="stats">{"".join(f"<div class='stat'><b>{escape(v)}</b><span>{escape(k)}</span></div>" for v, k in stats)}</div>
<p class="tally">{tally}</p>
<h2>Cost</h2>
<figure><img alt="Cost picture" src="{_data_uri(_cost_panels_png(cand, cost, cell))}"></figure>
<h2>Model's notes</h2>
<p>{escape(spec["notes"]) or "(none)"}</p>
<h2>Inputs</h2>
<div class="row">{inputs}</div>
<h2>The terms, in words</h2>
<p class="sub">cost = clamp({spec["base"]:g} + the terms below, 0, 1)</p>
<ol>{terms}</ol>
<p class="sub"><a href="view3d_vlm.html">3D view</a> · <a href="cost.png">cost.png</a> · <a href="prompt.md">prompt</a> · <a href="reply.txt">reply as received</a></p>
</main></body></html>
"""
    path = out_dir / "vlm_result.html"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    return path


def cost_layer(cost: np.ndarray) -> dict:
    """The cost as a layer for the 3D page."""
    from terrainpath.view3d import _cmap, _stops

    fn = _cmap(COST_CMAP, 0.0, 1.0)
    return {"key": "vlm", "name": "Model's cost", "rgb": fn(cost), "kind": "ramp",
            "legend": {"stops": _stops(fn), "lo": "0 safe", "hi": "1 dangerous"},
            "note": "The cost function a model wrote, seeing only the height and obstacle images, "
                    "evaluated at each cell. A planner would use it as a cost."}


def ingest(candidate_folder, out_dir, reply_text: str, cfg, title: str, run_info: dict | None = None) -> dict:
    """Read a reply into ``cost.png``, ``vlm_result.html``, ``cost_vlm.npy`` and ``view3d_vlm.html``.
    The reply is saved as ``reply.txt`` before it is checked, so a bad one is kept. ``run_info`` is
    shown on the result page (model, tokens, time)."""
    from terrainpath.view3d import write_view3d

    cand, out_dir = Path(candidate_folder), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "reply.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(reply_text)
    spec = parse_reply(reply_text)
    tm = T.load_terrain(cand)
    cell = cfg.grid.cell_size_m
    terrain = TerrainInputs.from_arrays(tm.ground, tm.slope_x, tm.slope_y, tm.field, cell)
    cost = cost_raster(spec, terrain)
    np.save(out_dir / "cost_vlm.npy", cost)
    pic = save_cost_png(cost, out_dir / "cost.png")
    count = count_functions(spec)
    page = write_result_page(cand, out_dir, spec, cost, cell, title, run_info)
    view = write_view3d(tm, cell, cfg.terrain, out_dir / "view3d_vlm.html", title,
                        [f"Mean cost {cost.mean():.2f}; {count['functions']} functions in {count['terms']} terms"],
                        extra_layers=[cost_layer(cost)], first="vlm")
    obstacle = T.obstacle_map(tm.label)
    return {"spec": spec, "notes": spec["notes"], **count, "files": [pic.name, page.name, view.name],
            "mean_on_obstacles": float(cost[obstacle].mean()) if obstacle.any() else float("nan"),
            "mean_off_obstacles": float(cost[~obstacle].mean())}


# --- Comparing results ----------------------------------------------------------------------------

def square_means(a: np.ndarray, n: int = GRID) -> np.ndarray:
    """Mean of ``a`` over each of ``n`` x ``n`` grid squares."""
    r = (np.arange(a.shape[0]) * n) // a.shape[0]
    c = (np.arange(a.shape[1]) * n) // a.shape[1]
    total = np.zeros((n, n))
    count = np.zeros((n, n))
    np.add.at(total, (r[:, None], c[None, :]), np.asarray(a, dtype=np.float64))
    np.add.at(count, (r[:, None], c[None, :]), 1.0)
    return total / count


def obstacle_share_grid(obstacle: np.ndarray, n: int = GRID) -> np.ndarray:
    """Share of obstacle cells in each grid square."""
    return square_means(obstacle, n)


def _cell_size(cand: Path, shape) -> float:
    try:
        meta = json.loads((cand / "terrain.meta.json").read_text(encoding="utf-8"))
        return float(meta["config"]["grid.cell_size_m"])
    except (OSError, KeyError, ValueError):
        return 32.0 / shape[1]


def compare_stats(candidate_folder, out_dir, n: int = GRID) -> dict:
    """How a result relates to the obstacle map, from ``cost_vlm.npy`` (so it reads the function
    form and the earlier grid form alike): the per-square mean cost's correlation with each square's
    obstacle share, the mean cost on obstacle and on free cells, and the squares costed well above
    what their obstacle share alone would suggest (where the height image changed the model's mind),
    named by their centre in metres."""
    cand, out_dir = Path(candidate_folder), Path(out_dir)
    cost = np.load(out_dir / "cost_vlm.npy").astype(np.float64)
    if (out_dir / "cost_grid.json").exists():
        saved = json.loads((out_dir / "cost_grid.json").read_text(encoding="utf-8"))
        form, terms, functions = "grid", 0, 0
    else:
        saved = parse_reply((out_dir / "reply.txt").read_text(encoding="utf-8"))
        count = count_functions(saved)
        form, terms, functions = "function", count["terms"], count["functions"]
    obstacle = np.load(cand / "obstacle.npy")
    grid = square_means(cost, n)
    share = obstacle_share_grid(obstacle, n)
    corr = float(np.corrcoef(grid.ravel(), share.ravel())[0, 1]) if grid.std() > 0 and share.std() > 0 else float("nan")
    fit = np.polyfit(share.ravel(), grid.ravel(), 1)
    resid = grid - np.polyval(fit, share)
    sq = obstacle.shape[1] * _cell_size(cand, obstacle.shape) / n
    above = [f"({(j + 0.5) * sq:g}, {(i + 0.5) * sq:g})" for i, j in zip(*np.nonzero((resid > 0.2) & (share < 0.1)))]
    return {"form": form, "terms": terms, "functions": functions, "correlation_with_obstacle_share": corr,
            "mean_on_obstacles": float(cost[obstacle].mean()) if obstacle.any() else float("nan"),
            "mean_off_obstacles": float(cost[~obstacle].mean()), "mean": float(cost.mean()),
            "min": float(cost.min()), "max": float(cost.max()), "obstacle_share": float(obstacle.mean()),
            "free_squares_rated_high": above, "notes": saved.get("notes", "")}


def save_comparison(items, path) -> Path:
    """One row per map: height input, obstacle input, cost over the relief, and its numbers.
    ``items`` is a list of (label, candidate folder, output folder)."""
    import matplotlib

    matplotlib.use("Agg")
    import textwrap

    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib import colormaps

    fig, axes = plt.subplots(len(items), 4, figsize=(22, 5.4 * len(items)), dpi=80,
                             gridspec_kw={"width_ratios": [1.15, 1, 1, 1.3]})
    axes = np.atleast_2d(axes)
    for row, (label, cand, out) in zip(axes, items):
        cand, out = Path(cand), Path(out)
        st = compare_stats(cand, out)
        cost = np.load(out / "cost_vlm.npy")
        for ax, name in ((row[0], "height.png"), (row[1], "obstacle.png")):
            ax.imshow(mpimg.imread(out / name))
            ax.axis("off")
        ground = np.load(cand / "ground.npy")
        obstacle = np.load(cand / "obstacle.npy")
        cell = _cell_size(cand, ground.shape)
        side = ground.shape[1] * cell
        g = np.where(np.isfinite(ground), ground, np.nanmin(ground))
        shade = hillshade(g, cell, 315, 45)
        rgb = np.asarray(colormaps[COST_CMAP](cost))[..., :3] * (0.55 + 0.45 * shade[..., None])
        rgb[obstacle] = (0.1, 0.1, 0.1)
        ax = row[2]
        ax.imshow(np.clip(rgb, 0, 1), extent=(0, side, side, 0), interpolation="nearest")
        _grid_axes(ax, side)
        ax = row[3]
        ax.axis("off")
        answer = (f"cost function, {st['functions']} functions in {st['terms']} terms" if st["form"] == "function"
                  else "16 x 16 grid (first prompt)")
        lines = [label, "answer: " + answer, "",
                 f"cost vs obstacle share: r = {st['correlation_with_obstacle_share']:.2f}",
                 f"mean on obstacles {st['mean_on_obstacles']:.2f}, on free ground {st['mean_off_obstacles']:.2f}",
                 f"cost {st['min']:.2f} to {st['max']:.2f}, obstacles {st['obstacle_share']:.0%} of the map",
                 "free squares costed high (centre x, y in m): " + (", ".join(st["free_squares_rated_high"]) or "none"), ""]
        lines += textwrap.wrap("Notes: " + st["notes"], 62)
        ax.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=11, family="sans-serif",
                transform=ax.transAxes)
        row[0].set_title("Input: height", fontsize=11)
        row[1].set_title("Input: obstacles", fontsize=11)
        row[2].set_title("Cost over relief (obstacles dark)", fontsize=11, pad=30)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", metadata={"Software": None})
    plt.close(fig)
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m terrainpath.vlm", description=__doc__.split("\n\n")[0])
    p.add_argument("action", choices=["inputs", "ingest"])
    p.add_argument("candidate")
    p.add_argument("out_dir")
    p.add_argument("reply", nargs="?", help="ingest: a text file holding the model's reply")
    p.add_argument("--given-dir", default=None, help="inputs: where the model will find the images")
    p.add_argument("--length-m", type=float, default=None,
                   help="inputs: the robot's length stated in the prompt (default: kart.length_m from the config)")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--override", default="configs/kart_tenth.yaml")
    args = p.parse_args(argv)
    from terrainpath.config import load_config

    cfg = load_config(args.config, args.override)
    if args.action == "inputs":
        length = cfg.kart.length_m if args.length_m is None else args.length_m
        print(make_inputs(args.candidate, args.out_dir, args.given_dir, length_m=length))
        return 0
    if args.reply is None:
        p.error("ingest needs the reply file")
    res = ingest(args.candidate, args.out_dir, Path(args.reply).read_text(encoding="utf-8"), cfg,
                 f"{Path(args.candidate).parent.name}: model's cost function")
    print(f"{res['functions']} functions in {res['terms']} terms "
          f"({', '.join(f'{k} x{v}' for k, v in res['by_name'].items())}); "
          f"mean cost on obstacle cells {res['mean_on_obstacles']:.2f}, elsewhere {res['mean_off_obstacles']:.2f}; "
          f"wrote {', '.join(res['files'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
