"""3D views of a site's classified height map: one self-contained HTML page, and a PNG.

The page draws the height grid as a mesh and paints one layer at a time on it: height, the kart's
traversability labels, the room for the robot's centre, slope, and a semantic class layer. It needs
no network and no library: the mesh and the layers are embedded, and the drawing is plain WebGL 2.

The semantic layer is a stand-in. The project has no source of semantic classes yet, so
``provisional_semantic_classes`` guesses five coarse classes from the generator's aerial colours,
only so the layer can be looked at. It is not written to ``data/`` as a raster and nothing in the
pipeline reads it.
"""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from terrainpath import terrain as T
from terrainpath.viz import hillshade

MESH_MAX_SIDE = 400          # mesh vertices per side at most; layers keep the grid's resolution
TEXTURE_MAX_SIDE = 2048
STATIC_MAX_SIDE = 220        # surface facets per side in the PNG

LABEL_RGB = {
    T.UNKNOWN: (110, 110, 118),
    T.TRAVERSABLE: (176, 204, 160),
    T.STEP: (200, 30, 74),
    T.SLOPE: (245, 158, 11),
    T.RAISED: (124, 58, 160),
    T.LOW: (47, 111, 183),
}
MARGIN_RGB = (250, 204, 21)      # free ground too close to an obstacle for the robot's centre
OBSTACLE_RGB = (150, 28, 46)
SEMANTIC_CLASSES = (             # provisional, guessed from aerial colour
    ("vegetation", (74, 140, 72)),
    ("bare soil", (188, 148, 96)),
    ("rock or built", (150, 150, 158)),
    ("snow or bright", (240, 240, 245)),
    ("shadow or water", (52, 70, 110)),
)


# ------------------------------------------------------------------ layers

def _cmap(name: str, lo: float = 0.0, hi: float = 1.0):
    from matplotlib import colormaps

    cm = colormaps[name]
    return lambda t: (np.asarray(cm(lo + (hi - lo) * np.clip(t, 0.0, 1.0)))[..., :3] * 255).astype(np.uint8)


def _stops(fn, n: int = 9) -> list[str]:
    return ["#%02x%02x%02x" % tuple(int(v) for v in fn(np.float64(i / (n - 1)))) for i in range(n)]


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


def provisional_semantic_classes(rgb: np.ndarray, smooth_cells: int = 5) -> np.ndarray:
    """A stand-in class per cell (index into ``SEMANTIC_CLASSES``) from colour alone.

    Bright and unsaturated is snow or bright; dark is shadow or water; green-dominant is vegetation;
    warm is bare soil; the rest is rock or built. Each cell then takes the majority of its
    ``smooth_cells`` square. These are guesses for looking at, not labels to train on.
    """
    c = np.asarray(rgb, np.float32) / 255.0
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    v = c.max(-1)
    s = (v - c.min(-1)) / np.maximum(v, 1e-6)
    cls = np.full(v.shape, 2, np.uint8)
    cls[r > b + 0.06] = 1
    cls[2 * g - r - b > 0.04] = 0
    cls[v < 0.22] = 4
    cls[(v > 0.8) & (s < 0.15)] = 3
    if smooth_cells > 1:
        votes = np.stack([ndimage.uniform_filter((cls == k).astype(np.float32), smooth_cells, mode="nearest")
                          for k in range(len(SEMANTIC_CLASSES))])
        cls = votes.argmax(0).astype(np.uint8)
    return cls


def build_layers(tm: T.TerrainMap, cell_size: float, terrain_cfg, rgb: np.ndarray | None = None) -> list[dict]:
    """The layers to paint on the mesh. Each has ``key``, ``name``, ``rgb`` (uint8 ``[rows, cols, 3]``),
    ``kind`` ("classes" or "ramp"), a ``legend`` and a one-line ``note``."""
    known = np.isfinite(tm.ground)
    n = tm.label.size
    layers = []

    lo, hi = (float(np.nanmin(tm.ground)), float(np.nanmax(tm.ground))) if known.any() else (0.0, 1.0)
    fn = _cmap("gist_earth", 0.2, 0.95)
    img = fn(np.where(known, (tm.ground - lo) / max(hi - lo, 1e-9), 0.0))
    img[~known] = LABEL_RGB[T.UNKNOWN]
    layers.append({"key": "height", "name": "Height", "rgb": img, "kind": "ramp",
                   "legend": {"stops": _stops(fn), "lo": f"{lo:.1f} m", "hi": f"{hi:.1f} m"},
                   "note": "Median ground height, the map the kart keeps."})

    img = np.zeros(tm.label.shape + (3,), np.uint8)
    items = []
    for code, name in enumerate(T.LABEL_NAMES):
        m = tm.label == code
        img[m] = LABEL_RGB[code]
        share = np.count_nonzero(m) / n
        if share or code in (T.TRAVERSABLE, T.STEP, T.SLOPE):
            items.append({"color": _hex(LABEL_RGB[code]), "label": name, "share": share})
    layers.append({"key": "label", "name": "Traversability", "rgb": img, "kind": "classes",
                   "legend": {"items": items},
                   "note": f"The kart's labels: a step is a height change over {terrain_cfg.max_step_m * 100:.0f} cm "
                           f"within {terrain_cfg.step_cells} cells, a slope is ground steeper than "
                           f"{math.degrees(terrain_cfg.max_slope_rad):.0f} degrees. Steps and slopes are obstacles."})

    half = 0.5 * terrain_cfg.robot_width_m
    obst = T.obstacle_map(tm.label)
    margin = ~obst & (tm.field < half)
    free = ~obst & ~margin
    fn = _cmap("YlGn", 0.25, 0.85)
    span = max(terrain_cfg.field_cap_m - half, 1e-9)
    img = fn(np.clip((tm.field - half) / span, 0, 1))
    img[margin] = MARGIN_RGB
    img[obst] = OBSTACLE_RGB
    layers.append({"key": "clearance", "name": "Robot clearance", "rgb": img, "kind": "classes",
                   "legend": {"items": [
                       {"color": _hex(OBSTACLE_RGB), "label": "obstacle or unknown", "share": float(obst.mean())},
                       {"color": _hex(MARGIN_RGB), "label": f"within {half:.2f} m of one (centre does not fit)",
                        "share": float(margin.mean())},
                       {"color": _stops(fn)[5], "label": "robot's centre fits; greener is farther from obstacles",
                        "share": float(free.mean())}]},
                   "note": "The obstacle field: distance from each cell to the nearest obstacle cell. "
                           "The planner keeps the robot's centre where it is at least half the robot's width."})

    sd = T.slope_deg(tm.slope_x, tm.slope_y)
    top = 2.0 * math.degrees(terrain_cfg.max_slope_rad)
    fn = _cmap("magma_r", 0.0, 0.9)
    img = fn(np.where(np.isfinite(sd), sd / top, 0.0))
    img[~np.isfinite(sd)] = LABEL_RGB[T.UNKNOWN]
    layers.append({"key": "slope", "name": "Slope", "rgb": img, "kind": "ramp",
                   "legend": {"stops": _stops(fn), "lo": "0°", "hi": f"{top:.0f}° and over",
                              "mark": {"at": 0.5, "label": f"limit {top / 2:.0f}°"}},
                   "note": "Steepness of the plane fitted to the ground around each cell. Gray: no plane "
                           "(unknown ground, or too few cells left beside a step)."})

    if rgb is not None:
        cls = provisional_semantic_classes(rgb)
        img = np.asarray([c for _, c in SEMANTIC_CLASSES], np.uint8)[cls]
        items = [{"color": _hex(c), "label": name, "share": float(np.mean(cls == k))}
                 for k, (name, c) in enumerate(SEMANTIC_CLASSES)]
        layers.append({"key": "semantic", "name": "Semantic (stand-in)", "rgb": img, "kind": "classes",
                       "legend": {"items": [i for i in items if i["share"] > 0]},
                       "note": "Stand-in only: classes guessed from the generator's aerial colours so this "
                               "layer can be looked at. The real source of semantic classes is not decided."})
    return layers


# ------------------------------------------------------------------ HTML page

def _png_uri(rgb: np.ndarray) -> str:
    img = Image.fromarray(np.ascontiguousarray(rgb), "RGB")
    if max(img.size) > TEXTURE_MAX_SIDE:
        f = TEXTURE_MAX_SIDE / max(img.size)
        img = img.resize((max(1, round(img.size[0] * f)), max(1, round(img.size[1] * f))), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def mesh_heights(ground: np.ndarray) -> tuple[np.ndarray, int]:
    """The mesh's heights (unknown cells at the lowest known height) and the stride between its
    vertices in grid cells."""
    stride = max(1, math.ceil((max(ground.shape) - 1) / (MESH_MAX_SIDE - 1)))
    g = np.asarray(ground, np.float32)[::stride, ::stride]
    floor = float(np.nanmin(g)) if np.isfinite(g).any() else 0.0
    return np.where(np.isfinite(g), g, floor).astype("<f4"), stride


def write_view3d(tm: T.TerrainMap, cell_size: float, terrain_cfg, path, title: str, facts: list[str],
                 rgb: np.ndarray | None = None, extra_layers=(), first: str | None = None) -> Path:
    """Write the self-contained 3D page to ``path``. ``facts`` are short lines shown under the title.
    ``extra_layers`` are more layers in ``build_layers``' form; ``first`` is the key shown on opening
    (the traversability labels when None)."""
    layers = build_layers(tm, cell_size, terrain_cfg, rgb) + list(extra_layers)
    z, stride = mesh_heights(tm.ground)
    data = {
        "title": title,
        "facts": facts,
        "rows": int(z.shape[0]), "cols": int(z.shape[1]),
        "dx": float(cell_size * stride),
        "z": base64.b64encode(z.tobytes()).decode("ascii"),
        "first": first,
        "layers": [{"key": l["key"], "name": l["name"], "kind": l["kind"], "legend": l["legend"],
                    "note": l["note"], "img": _png_uri(l["rgb"])} for l in layers],
    }
    html = _PAGE.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    return path


# ------------------------------------------------------------------ PNG

def save_static_render(tm: T.TerrainMap, cell_size: float, terrain_cfg, path, cfg, title: str,
                       rgb: np.ndarray | None = None, keys=("height", "label", "clearance", "semantic")) -> Path:
    """A PNG with one shaded 3D surface per layer in ``keys`` (those that exist), heights true to scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    layers = [l for l in build_layers(tm, cell_size, terrain_cfg, rgb) if l["key"] in keys]
    stride = max(1, math.ceil(max(tm.ground.shape) / STATIC_MAX_SIDE))
    g = np.asarray(tm.ground, np.float32)
    floor = float(np.nanmin(g)) if np.isfinite(g).any() else 0.0
    g = np.where(np.isfinite(g), g, floor)
    shade = hillshade(g, cell_size, cfg.viz.hillshade_azimuth_deg, cfg.viz.hillshade_altitude_deg)
    gs, sh = g[::stride, ::stride], shade[::stride, ::stride]
    rows, cols = gs.shape
    x = np.arange(cols) * cell_size * stride
    y = (rows - 1 - np.arange(rows)) * cell_size * stride      # north up
    X, Y = np.meshgrid(x, y)
    fig = plt.figure(figsize=(6.4 * len(layers), 6.2), dpi=110)
    for i, l in enumerate(layers):
        ax = fig.add_subplot(1, len(layers), i + 1, projection="3d")
        col = l["rgb"][::stride, ::stride].astype(np.float32) / 255.0
        col = np.clip(col * (0.45 + 0.75 * sh[..., None]), 0, 1)
        ax.plot_surface(X, Y, gs, facecolors=col[:-1, :-1], rstride=1, cstride=1, linewidth=0,
                        antialiased=False, shade=False)
        ax.set_box_aspect((x.max() - x.min(), y.max() - y.min(), max(float(gs.max() - gs.min()), 1e-6)))
        ax.view_init(elev=38, azim=-62)
        ax.set_title(l["name"], fontsize=12)
        ax.set_xlabel("east, m")
        ax.set_ylabel("north, m")
        ax.set_zlabel("m")
        if l["kind"] == "classes":
            ax.legend(handles=[Patch(color=it["color"], label=f"{it['label'].split(';')[0]}  {it['share']:.0%}")
                               for it in l["legend"]["items"]], loc="upper left", fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", metadata={"Software": None})
    plt.close(fig)
    return path


# ------------------------------------------------------------------ stage

VIEW_NAME = "view3d.html"
RENDER_NAME = "terrain_3d.png"


def _has_aerial(folder: Path) -> bool:
    """False for a site made from an elevation raster, whose colour grid is only shaded relief."""
    meta_path = folder / "align.meta.json"
    if not meta_path.is_file():
        return True
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return bool(meta.get("grid_meta", {}).get("raw_site", {}).get("has_aerial", True))


def run_view3d(site_folder_data, site_name: str, cfg) -> dict:
    """Write ``view3d.html`` and ``terrain_3d.png`` in ``data/<site>/`` from the terrain stage's files."""
    folder = Path(site_folder_data)
    tm = T.load_terrain(folder)
    cell = cfg.grid.cell_size_m
    rgb_path = folder / "rgb.npy"
    rgb = np.load(rgb_path) if rgb_path.is_file() and _has_aerial(folder) else None
    s = T.terrain_summary(tm, cell, cfg.terrain)
    rows, cols = tm.label.shape
    title = f"{site_name}: classified height map"
    facts = [
        f"{cols * cell:.0f} m × {rows * cell:.0f} m, {cols} × {rows} cells of {cell * 100:.0f} cm, "
        f"relief {s['relief_m']:.1f} m",
        f"Terrain scaled to {cfg.scale.xy:g} of real size (height {cfg.scale.z:g})",
        f"Kart {cfg.terrain.robot_width_m:.2f} m wide: its centre fits on {s['share_robot_free']:.0%} of the map, "
        f"{s['largest_free_region_share']:.0%} of that in one connected region",
    ]
    html = write_view3d(tm, cell, cfg.terrain, folder / VIEW_NAME, title, facts, rgb)
    png = save_static_render(tm, cell, cfg.terrain, folder / RENDER_NAME, cfg, title, rgb)
    return {"files": [html.name, png.name], "summary": s}


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Terrain 3D view</title>
<style>
  :root { --bg:#f4f5f2; --panel:#ffffff; --ink:#1c211c; --muted:#5b655b; --line:#d9ddd5; --accent:#2f6b4f; --sky:#e9eee8; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#141714; --panel:#1d221d; --ink:#e8ece6; --muted:#9aa59a; --line:#2f362f; --accent:#7fc7a2; --sky:#0f120f; }
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body { background: var(--bg); color: var(--ink); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; display: flex; flex-direction: column; }
  header { padding: 12px 16px 8px; }
  h1 { font-size: 17px; margin: 0 0 4px; font-weight: 650; letter-spacing: -0.01em; }
  .facts { color: var(--muted); font-size: 12.5px; margin: 0; padding: 0; list-style: none; display: flex; flex-wrap: wrap; gap: 2px 18px; }
  main { flex: 1; min-height: 0; display: flex; gap: 12px; padding: 0 16px 16px; }
  .stage { position: relative; flex: 1; min-width: 0; min-height: 280px; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: var(--sky); }
  canvas { width: 100%; height: 100%; display: block; touch-action: none; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .hint { position: absolute; left: 10px; bottom: 8px; font-size: 11.5px; color: var(--muted); pointer-events: none; }
  aside { width: 290px; flex: none; display: flex; flex-direction: column; gap: 12px; overflow: auto; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 12px; }
  .card h2 { font-size: 11px; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); margin: 0 0 8px; font-weight: 600; }
  .layers { display: grid; gap: 6px; }
  .layers button { text-align: left; padding: 8px 10px; border-radius: 7px; border: 1px solid var(--line); background: transparent; color: var(--ink); font: inherit; cursor: pointer; }
  .layers button:hover { border-color: var(--accent); }
  .layers button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--panel); font-weight: 600; }
  .note { color: var(--muted); font-size: 12.5px; margin: 10px 0 0; }
  .legend { display: grid; gap: 6px; }
  .item { display: grid; grid-template-columns: 14px 1fr auto; gap: 8px; align-items: start; font-size: 12.5px; }
  .sw { width: 14px; height: 14px; border-radius: 3px; margin-top: 2px; border: 1px solid rgba(0,0,0,.18); }
  .pct { font-variant-numeric: tabular-nums; color: var(--muted); }
  .ramp { height: 14px; border-radius: 4px; border: 1px solid rgba(0,0,0,.18); position: relative; }
  .ramp i { position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--ink); }
  .ends { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-top: 4px; }
  label.row { display: grid; grid-template-columns: 1fr auto; gap: 6px; font-size: 12.5px; align-items: center; }
  input[type=range] { grid-column: 1 / -1; width: 100%; accent-color: var(--accent); }
  .ghost { padding: 6px 10px; border-radius: 7px; border: 1px solid var(--line); background: transparent; color: var(--ink); font: inherit; cursor: pointer; margin-top: 8px; }
  .err { padding: 20px; color: var(--muted); }
  @media (max-width: 760px) { main { flex-direction: column; } aside { width: auto; } .stage { min-height: 56vh; } }
</style>
</head>
<body>
<header><h1 id="title"></h1><ul class="facts" id="facts"></ul></header>
<main>
  <div class="stage"><canvas id="gl"></canvas><div class="hint">Drag to turn &middot; scroll to zoom &middot; right-drag or shift-drag to move</div></div>
  <aside>
    <div class="card"><h2>Layer</h2><div class="layers" id="layers"></div><p class="note" id="note"></p></div>
    <div class="card"><h2>Legend</h2><div class="legend" id="legend"></div></div>
    <div class="card"><h2>View</h2>
      <label class="row"><span>Height exaggeration</span><span id="exv">1.0&times;</span>
        <input id="ex" type="range" min="1" max="5" step="0.1" value="1"></label>
      <button class="ghost" id="reset">Reset view</button> <button class="ghost" id="top">Top down</button>
    </div>
  </aside>
</main>
<script>
"use strict";
const D = /*DATA*/null;
const $ = id => document.getElementById(id);
$("title").textContent = D.title; document.title = D.title;
for (const f of D.facts) { const li = document.createElement("li"); li.textContent = f; $("facts").appendChild(li); }

const canvas = $("gl");
const gl = canvas.getContext("webgl2", {antialias: true});
if (!gl) { canvas.parentElement.innerHTML = '<p class="err">This view needs WebGL 2, which this browser did not provide.</p>'; throw new Error("no webgl2"); }

// ---- mesh
const R = D.rows, C = D.cols, dx = D.dx;
const zbuf = Uint8Array.from(atob(D.z), c => c.charCodeAt(0));
const Z = new Float32Array(zbuf.buffer);
let zmin = Infinity, zmax = -Infinity;
for (const v of Z) { if (v < zmin) zmin = v; if (v > zmax) zmax = v; }
const W = (C - 1) * dx, H = (R - 1) * dx;
const pos = new Float32Array(R * C * 3), uv = new Float32Array(R * C * 2), grad = new Float32Array(R * C * 2);
for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
  const i = r * C + c;
  pos[3 * i] = c * dx; pos[3 * i + 1] = (R - 1 - r) * dx; pos[3 * i + 2] = Z[i] - zmin;
  uv[2 * i] = (c + 0.5) / C; uv[2 * i + 1] = (r + 0.5) / R;
  const cl = Math.max(c - 1, 0), cr = Math.min(c + 1, C - 1), ru = Math.max(r - 1, 0), rd = Math.min(r + 1, R - 1);
  grad[2 * i] = (Z[r * C + cr] - Z[r * C + cl]) / ((cr - cl) * dx);          // rise per m east
  grad[2 * i + 1] = (Z[ru * C + c] - Z[rd * C + c]) / ((rd - ru) * dx);      // rise per m north
}
const idx = new Uint32Array((R - 1) * (C - 1) * 6);
let k = 0;
for (let r = 0; r < R - 1; r++) for (let c = 0; c < C - 1; c++) {
  const a = r * C + c, b = a + 1, d = a + C, e = d + 1;
  idx[k++] = a; idx[k++] = d; idx[k++] = b; idx[k++] = b; idx[k++] = d; idx[k++] = e;
}

function shader(type, src) {
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, shader(gl.VERTEX_SHADER, `#version 300 es
in vec3 aPos; in vec2 aUV; in vec2 aGrad;
uniform mat4 uMVP; uniform float uEx;
out vec2 vUV; out vec3 vN;
void main() {
  vUV = aUV;
  vN = normalize(vec3(-aGrad.x * uEx, -aGrad.y * uEx, 1.0));
  gl_Position = uMVP * vec4(aPos.xy, aPos.z * uEx, 1.0);
}`));
gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, `#version 300 es
precision highp float;
in vec2 vUV; in vec3 vN;
uniform sampler2D uTex;
out vec4 o;
void main() {
  vec3 n = normalize(vN);
  vec3 L = normalize(vec3(-0.45, 0.55, 0.70));
  float lit = 0.42 + 0.68 * max(dot(n, L), 0.0);
  o = vec4(texture(uTex, vUV).rgb * lit, 1.0);
}`));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);
const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
function attr(name, data, size) {
  const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
}
attr("aPos", pos, 3); attr("aUV", uv, 2); attr("aGrad", grad, 2);
const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
const uMVP = gl.getUniformLocation(prog, "uMVP"), uEx = gl.getUniformLocation(prog, "uEx");
gl.enable(gl.DEPTH_TEST);

// ---- layers
const textures = {};
let current = null, dirty = true;
function loadLayer(l) {
  return new Promise(res => {
    const im = new Image();
    im.onload = () => {
      const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, im);
      const f = l.kind === "classes" ? gl.NEAREST : gl.LINEAR;
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, f);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      textures[l.key] = t; res();
    };
    im.src = l.img;
  });
}
function pct(x) { return x >= 0.0995 ? Math.round(x * 100) + "%" : (x * 100).toFixed(1) + "%"; }
function show(key) {
  current = D.layers.find(l => l.key === key);
  for (const b of $("layers").children) b.setAttribute("aria-pressed", b.dataset.key === key);
  $("note").textContent = current.note;
  const lg = $("legend"); lg.textContent = "";
  if (current.kind === "classes") {
    for (const it of current.legend.items) {
      const row = document.createElement("div"); row.className = "item";
      const sw = document.createElement("span"); sw.className = "sw"; sw.style.background = it.color;
      const tx = document.createElement("span"); tx.textContent = it.label;
      const p = document.createElement("span"); p.className = "pct"; p.textContent = pct(it.share);
      row.append(sw, tx, p); lg.appendChild(row);
    }
  } else {
    const ramp = document.createElement("div"); ramp.className = "ramp";
    ramp.style.background = "linear-gradient(90deg," + current.legend.stops.join(",") + ")";
    const ends = document.createElement("div"); ends.className = "ends";
    const a = document.createElement("span"); a.textContent = current.legend.lo;
    const b = document.createElement("span"); b.textContent = current.legend.hi;
    ends.append(a, b);
    if (current.legend.mark) {
      const m = document.createElement("i"); m.style.left = (current.legend.mark.at * 100) + "%"; ramp.appendChild(m);
      const mid = document.createElement("span"); mid.textContent = current.legend.mark.label; ends.insertBefore(mid, b);
    }
    lg.append(ramp, ends);
  }
  dirty = true;
}
for (const l of D.layers) {
  const b = document.createElement("button"); b.textContent = l.name; b.dataset.key = l.key;
  b.onclick = () => show(l.key); $("layers").appendChild(b);
}

// ---- camera
const cam = {az: 0, el: 0, dist: 1, tx: 0, ty: 0};
let ex = 1;
function resetCam(top) {
  cam.az = top ? 0 : -0.62; cam.el = top ? Math.PI / 2 - 0.001 : 0.72; cam.dist = (top ? 1.75 : 1.95) * Math.max(W, H);
  cam.tx = W / 2; cam.ty = H / 2; dirty = true;
}
function mul(a, b) { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let i = 0; i < 4; i++) s += a[i * 4 + r] * b[c * 4 + i]; o[c * 4 + r] = s; } return o; }
function persp(fovy, asp, n, f) { const t = 1 / Math.tan(fovy / 2); return new Float32Array([t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0]); }
function norm(v) { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function lookAt(e, t, up) {
  const f = norm([t[0] - e[0], t[1] - e[1], t[2] - e[2]]), s = norm(cross(f, up)), u = cross(s, f);
  return new Float32Array([s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0,
    -(s[0] * e[0] + s[1] * e[1] + s[2] * e[2]), -(u[0] * e[0] + u[1] * e[1] + u[2] * e[2]), f[0] * e[0] + f[1] * e[1] + f[2] * e[2], 1]);
}
function draw() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h);
  const sky = getComputedStyle(document.documentElement).getPropertyValue("--sky").trim() || "#e9eee8";
  const n = parseInt(sky.slice(1), 16);
  gl.clearColor((n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (!current || !textures[current.key]) return;
  const tz = (zmax - zmin) * ex / 2;
  const t = [cam.tx, cam.ty, tz];
  const e = [t[0] + cam.dist * Math.cos(cam.el) * Math.sin(cam.az), t[1] - cam.dist * Math.cos(cam.el) * Math.cos(cam.az), t[2] + cam.dist * Math.sin(cam.el)];
  const mvp = mul(persp(0.7, w / h, cam.dist * 0.02, cam.dist * 20 + 4 * Math.max(W, H)), lookAt(e, t, [0, 0, 1]));
  gl.uniformMatrix4fv(uMVP, false, mvp); gl.uniform1f(uEx, ex);
  gl.bindTexture(gl.TEXTURE_2D, textures[current.key]);
  gl.drawElements(gl.TRIANGLES, idx.length, gl.UNSIGNED_INT, 0);
}
function loop() { if (dirty) { dirty = false; draw(); } requestAnimationFrame(loop); }

// ---- input
const ptrs = new Map(); let pinch = 0;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("pointerdown", e => { canvas.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, {x: e.clientX, y: e.clientY, b: e.button, s: e.shiftKey}); });
canvas.addEventListener("pointerup", e => { ptrs.delete(e.pointerId); pinch = 0; });
canvas.addEventListener("pointercancel", e => { ptrs.delete(e.pointerId); pinch = 0; });
canvas.addEventListener("pointermove", e => {
  const p = ptrs.get(e.pointerId); if (!p) return;
  const ddx = e.clientX - p.x, ddy = e.clientY - p.y; p.x = e.clientX; p.y = e.clientY;
  if (ptrs.size === 2) {
    const [a, b] = [...ptrs.values()]; const d = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch) cam.dist = Math.min(Math.max(cam.dist * pinch / d, 0.05 * Math.max(W, H)), 8 * Math.max(W, H));
    pinch = d;
  } else if (p.b === 2 || p.s) {
    const s = cam.dist / canvas.clientHeight * 1.2;
    cam.tx += (-ddx * Math.cos(cam.az) - ddy * Math.sin(cam.az)) * s;
    cam.ty += (-ddx * Math.sin(cam.az) + ddy * Math.cos(cam.az)) * s;
  } else {
    cam.az -= ddx * 0.006;
    cam.el = Math.min(Math.max(cam.el + ddy * 0.006, 0.05), Math.PI / 2 - 0.001);
  }
  dirty = true;
});
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  cam.dist = Math.min(Math.max(cam.dist * Math.exp(e.deltaY * 0.0012), 0.05 * Math.max(W, H)), 8 * Math.max(W, H)); dirty = true;
}, {passive: false});
$("ex").addEventListener("input", e => { ex = +e.target.value; $("exv").textContent = ex.toFixed(1) + "×"; dirty = true; });
$("reset").onclick = () => resetCam(false);
$("top").onclick = () => resetCam(true);
window.addEventListener("resize", () => { dirty = true; });
if (window.matchMedia) window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { dirty = true; });

resetCam(false);
Promise.all(D.layers.map(loadLayer)).then(() => {
  const want = new URLSearchParams(location.search).get("layer");
  const dflt = D.first && D.layers.some(l => l.key === D.first) ? D.first : (D.layers.some(l => l.key === "label") ? "label" : D.layers[0].key);
  show(D.layers.some(l => l.key === want) ? want : dflt);
  loop();
});
</script>
</body>
</html>
"""
