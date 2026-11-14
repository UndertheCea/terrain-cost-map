"""Images for people (and later the VLM) to look at. No windows; every function writes a PNG."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image


def hillshade(height, cell_size, azimuth_deg, altitude_deg) -> np.ndarray:
    """Shaded relief in [0, 1] (float32). Azimuth is clockwise from north (light comes from there)."""
    h = np.asarray(height, dtype=np.float32)
    if h.shape[0] < 2 or h.shape[1] < 2:
        return np.full(h.shape, math.sin(math.radians(altitude_deg)), np.float32)
    dzdy, dzdx = np.gradient(h, float(cell_size))  # rows run south, columns run east
    az, alt = math.radians(azimuth_deg), math.radians(altitude_deg)
    lx, ly, lz = math.sin(az) * math.cos(alt), -math.cos(az) * math.cos(alt), math.sin(alt)
    shade = (-dzdx * lx - dzdy * ly + lz) / np.sqrt(dzdx * dzdx + dzdy * dzdy + 1.0)
    return np.clip(shade, 0.0, 1.0).astype(np.float32)


def _downsample(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    f = max_side / longest
    return img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BOX)


def save_alignment_preview(site_grid, path, cfg) -> None:
    """Hillshade blended 50/50 over the colour grid, invalid cells darkened, written as a PNG."""
    hs = hillshade(site_grid.height, site_grid.cell_size,
                   cfg.viz.hillshade_azimuth_deg, cfg.viz.hillshade_altitude_deg)
    rgb = np.asarray(site_grid.rgb, dtype=np.float32)
    out = 0.5 * rgb + 0.5 * (hs[..., None] * 255.0)
    out = np.where(np.asarray(site_grid.valid)[..., None], out, out * 0.35)
    img = Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8), "RGB")
    img = _downsample(img, int(cfg.viz.preview_max_side_px))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")


# ---------------------------------------------------------------- previews with matplotlib
import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import ImageDraw, ImageFont  # noqa: E402

# Styling constants (not tunables of the pipeline).
BLOCKED_RGB = (255, 0, 255)          # magenta: never produced by viridis
COST_CMAP = "viridis"
FIG_DPI = 100
TITLE_FONT_SIZE = 9
ROUTE_LINE_WIDTH = 2.4
ROUTE_WIDTH_STEP = 0.7               # extra presets on one route are drawn thinner, on top
SHORTEST_STYLE = "--"
SHORTEST_COLOR = (0.0, 0.0, 0.0)
ENDPOINT_MARKER_SIZE = 8
PRESET_CMAP = "tab10"
GRID_LINE_RGBA = (255, 255, 255, 90)
GRID_LINE_WIDTH = 1
LABEL_FILL = (255, 255, 255, 255)
LABEL_TEXT = (0, 0, 0, 255)
LABEL_OUTLINE = (200, 0, 0, 255)
LABEL_OUTLINE_WIDTH = 2
LABEL_FONT_FRACTION = 0.25           # label font height as a fraction of the patch side in px
LABEL_MIN_FONT_PX = 9
LABEL_PAD_PX = 2
PATH_RGBA = (255, 230, 0, 255)
PATH_WIDTH_PX = 3
MIN_PATCH_PX = 48                    # a patch is scaled up to at least this many pixels
MAX_PANEL_SIDE_PX = 2048
PANEL_GAP_PX = 8


def _save_fig(fig, path, cfg) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", dpi=FIG_DPI)
    plt.close(fig)
    img = Image.open(path)
    img.load()
    small = _downsample(img.convert("RGB"), int(cfg.viz.preview_max_side_px))
    small.save(path, format="PNG")


def _fig_for(shape_hw, cfg, n_panels=1, extra_w=0.12):
    """Figure whose pixel size stays within ``preview_max_side_px`` (longer side)."""
    h, w = max(1, shape_hw[0]), max(1, shape_hw[1])
    side = int(cfg.viz.preview_max_side_px) / FIG_DPI
    total_w, total_h = w * n_panels * (1 + extra_w), h
    f = side / max(total_w, total_h)
    return plt.figure(figsize=(max(total_w * f, 1.0), max(total_h * f, 1.0) + 0.4), dpi=FIG_DPI)


def cost_to_rgb(cost) -> np.ndarray:
    """Cost grid -> uint8 [H, W, 3]; finite values on viridis scaled to the finite range,
    non-finite (blocked) cells exactly ``BLOCKED_RGB``."""
    c = np.asarray(cost, dtype=np.float64)
    finite = np.isfinite(c)
    out = np.zeros(c.shape + (3,), np.uint8)
    if finite.any():
        lo, hi = _cost_range(c)
        t = np.zeros(c.shape) if hi <= lo else (np.where(finite, c, lo) - lo) / (hi - lo)
        out[:] = np.round(colormaps[COST_CMAP](np.clip(t, 0, 1))[..., :3] * 255).astype(np.uint8)
    out[~finite] = BLOCKED_RGB
    return out


def _cost_range(cost) -> tuple[float, float]:
    c = np.asarray(cost, dtype=np.float64)
    f = c[np.isfinite(c)]
    return (float(f.min()), float(f.max())) if f.size else (0.0, 1.0)


def _colorbar(fig, ax, lo, hi, label=""):
    if hi <= lo:
        hi = lo + 1.0
    sm = ScalarMappable(Normalize(lo, hi), cmap=COST_CMAP)
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(label, fontsize=TITLE_FONT_SIZE)
    cb.ax.tick_params(labelsize=TITLE_FONT_SIZE - 1)


def save_cost_preview(cost, path, cfg, title=None) -> None:
    """Heat map of a cost grid; blocked (non-finite) cells in magenta; colour bar."""
    cost = np.asarray(cost)
    fig = _fig_for(cost.shape, cfg)
    ax = fig.add_subplot(111)
    ax.imshow(cost_to_rgb(cost), interpolation="nearest")
    ax.set_axis_off()
    lo, hi = _cost_range(cost)
    _colorbar(fig, ax, lo, hi, "cost (magenta = blocked)")
    if title:
        ax.set_title(title, fontsize=TITLE_FONT_SIZE)
    _save_fig(fig, path, cfg)


def preset_colors(names) -> dict[str, tuple[float, float, float]]:
    """Deterministic colour per preset name (independent of input order); 'shortest' is black."""
    cmap = colormaps[PRESET_CMAP]
    out, i = {}, 0
    for n in sorted(set(names)):
        if n == "shortest":
            out[n] = SHORTEST_COLOR
        else:
            out[n] = tuple(float(x) for x in cmap(i % cmap.N)[:3])
            i += 1
    return out


def save_routes_preview(rgb_tile, routes, path, cfg, title=None) -> None:
    """One tile's colour image with every route drawn on it.

    Each route is a dict with ``polyline_uv`` ([n, 2], tile frame (u, v) in [-1, 1], u east,
    v south, (-1, -1) the north-west tile corner), ``presets`` (list of names) and
    ``is_shortest``. A route shared by several presets is drawn once per preset, thinner each
    time, so every preset colour stays visible. Start (circle) and goal (star) are marked.
    """
    rgb = np.asarray(rgb_tile)
    h, w = rgb.shape[:2]
    fig = _fig_for((h, w), cfg)
    ax = fig.add_subplot(111)
    ax.imshow(rgb, interpolation="nearest", extent=(-1, 1, 1, -1))
    cols = preset_colors([p for r in routes for p in r["presets"]])
    for r in routes:
        pl = np.asarray(r["polyline_uv"], dtype=float)
        for k, p in enumerate(r["presets"]):
            ax.plot(pl[:, 0], pl[:, 1], color=cols[p],
                    lw=max(0.8, ROUTE_LINE_WIDTH - k * ROUTE_WIDTH_STEP),
                    ls=SHORTEST_STYLE if r.get("is_shortest") else "-")
    if routes:
        first = np.asarray(routes[0]["polyline_uv"], dtype=float)
        ax.plot(*first[0], "o", color="white", mec="black", ms=ENDPOINT_MARKER_SIZE)
        ax.plot(*first[-1], "*", color="white", mec="black", ms=ENDPOINT_MARKER_SIZE + 4)
    handles = [Line2D([], [], color=c, lw=ROUTE_LINE_WIDTH, label=n) for n, c in cols.items()]
    handles += [Line2D([], [], marker="o", color="white", mec="black", ls="", label="start"),
                Line2D([], [], marker="*", color="white", mec="black", ls="", label="goal")]
    ax.legend(handles=handles, fontsize=TITLE_FONT_SIZE - 1, loc="upper left", framealpha=0.8)
    ax.set_xlim(-1, 1)
    ax.set_ylim(1, -1)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=TITLE_FONT_SIZE)
    _save_fig(fig, path, cfg)


def save_belief_preview(cost, count, path, cfg, patch_cells) -> None:
    """Semantic cost grid next to the per-patch score count (``count[::patch_cells, ::patch_cells]``)."""
    cost, count = np.asarray(cost), np.asarray(count)
    pc = count[::patch_cells, ::patch_cells]
    fig = _fig_for(cost.shape, cfg, n_panels=2, extra_w=0.3)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.imshow(cost_to_rgb(cost), interpolation="nearest")
    ax1.set_title("semantic cost", fontsize=TITLE_FONT_SIZE)
    lo, hi = _cost_range(cost)
    _colorbar(fig, ax1, lo, hi)
    im = ax2.imshow(pc, interpolation="nearest", cmap=COST_CMAP)
    ax2.set_title("scores per patch", fontsize=TITLE_FONT_SIZE)
    cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=TITLE_FONT_SIZE - 1)
    for ax in (ax1, ax2):
        ax.set_axis_off()
    _save_fig(fig, path, cfg)


# ---------------------------------------------------------------- marked tile (for the VLM)
def _font(px: int):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:  # old Pillow
        return ImageFont.load_default()


def _marked_panels(rgb_tile, height_tile, cell_size, patch_cells, patch_ids, cfg,
                   tile_origin_patch=(0, 0), paths=None):
    """Build the two annotated panels. Returns ``(colour_panel, relief_panel, numbering, boxes)``;
    ``boxes`` maps number -> (x0, y0, x1, y1) label box in panel pixels (same on both panels)."""
    rgb = np.asarray(rgb_tile)
    h, w = rgb.shape[:2]
    scale = max(1, math.ceil(MIN_PATCH_PX / patch_cells))
    scale = max(1, min(scale, MAX_PANEL_SIDE_PX // max(h, w)))
    hs = hillshade(height_tile, cell_size, cfg.viz.hillshade_azimuth_deg,
                   cfg.viz.hillshade_altitude_deg)
    relief = np.repeat(np.clip(np.round(hs * 255), 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    size = (w * scale, h * scale)
    panels = [Image.fromarray(a.astype(np.uint8), "RGB").resize(size, Image.NEAREST).convert("RGBA")
              for a in (rgb, relief)]
    pw = patch_cells * scale
    n_pr, n_pc = -(-h // patch_cells), -(-w // patch_cells)
    local = {}
    for pid in sorted({(int(a), int(b)) for a, b in patch_ids}):
        r, c = pid[0] - tile_origin_patch[0], pid[1] - tile_origin_patch[1]
        if 0 <= r < n_pr and 0 <= c < n_pc:
            local[pid] = (r, c)
    numbering = {i + 1: pid for i, pid in enumerate(sorted(local))}
    font = _font(max(LABEL_MIN_FONT_PX, round(LABEL_FONT_FRACTION * pw)))
    boxes = {}
    for d_img in panels:
        overlay = Image.new("RGBA", d_img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        for r in range(n_pr + 1):
            y = min(r * pw, size[1] - 1)
            d.line([(0, y), (size[0], y)], fill=GRID_LINE_RGBA, width=GRID_LINE_WIDTH)
        for c in range(n_pc + 1):
            x = min(c * pw, size[0] - 1)
            d.line([(x, 0), (x, size[1])], fill=GRID_LINE_RGBA, width=GRID_LINE_WIDTH)
        for pl in paths or []:
            pts = [(float(x) / cell_size * scale, float(y) / cell_size * scale)
                   for x, y in np.asarray(pl)]
            if len(pts) > 1:
                d.line(pts, fill=PATH_RGBA, width=PATH_WIDTH_PX, joint="curve")
        for num, pid in numbering.items():
            r, c = local[pid]
            x0, y0 = c * pw + 1, r * pw + 1
            l, t, rr, b = d.textbbox((0, 0), str(num), font=font)
            box = (x0, y0, x0 + (rr - l) + 2 * LABEL_PAD_PX, y0 + (b - t) + 2 * LABEL_PAD_PX)
            d.rectangle(box, fill=LABEL_FILL, outline=LABEL_OUTLINE, width=LABEL_OUTLINE_WIDTH)
            d.text((x0 + LABEL_PAD_PX - l, y0 + LABEL_PAD_PX - t), str(num), font=font,
                   fill=LABEL_TEXT)
            boxes[num] = box
        d_img.alpha_composite(overlay)
    return panels[0].convert("RGB"), panels[1].convert("RGB"), numbering, boxes


def save_marked_tile(rgb_tile, height_tile, cell_size, patch_cells, patch_ids, path, cfg,
                     tile_origin_patch=(0, 0), paths=None) -> dict[int, tuple[int, int]]:
    """Colour panel and hillshade panel side by side, patch grid and numbers on both.

    ``patch_ids`` are SITE patch ids; ids outside the tile are skipped. Numbers run 1..N over the
    sorted remaining ids; returns ``{number: patch_id}``. ``paths`` are tile-metre ``[n, 2]``
    (x east, y south) polylines drawn on top. Panels are scaled up (integer factor) so a patch is
    at least ``MIN_PATCH_PX`` wide, capped at ``MAX_PANEL_SIDE_PX`` per panel side.
    """
    a, b, numbering, _ = _marked_panels(rgb_tile, height_tile, cell_size, patch_cells, patch_ids,
                                        cfg, tile_origin_patch, paths)
    sheet = Image.new("RGB", (a.width * 2 + PANEL_GAP_PX, a.height), (255, 255, 255))
    sheet.paste(a, (0, 0))
    sheet.paste(b, (a.width + PANEL_GAP_PX, 0))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, format="PNG")
    return numbering


# ---------------------------------------------------------------- blind check sheet
def make_blind_check_sheet(pairs, out_dir, cfg, rng) -> Path:
    """Write ``pair_<id>.png`` (Left/Right, random order from ``rng``) and ``answer_key.json``.

    Uses the first ``cfg.viz.blind_check_n`` pairs. Returns the answer key path.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = {}
    for pair in list(pairs)[: int(cfg.viz.blind_check_n)]:
        left, right = ("b", "a") if bool(rng.integers(2)) else ("a", "b")
        rgb = np.asarray(pair["rgb_tile"])
        fig = _fig_for((rgb.shape[0], rgb.shape[1]), cfg, n_panels=2, extra_w=0.05)
        for ax, side, name in zip(fig.subplots(1, 2), (left, right), ("Left", "Right")):
            ax.imshow(rgb, interpolation="nearest", extent=(-1, 1, 1, -1))
            pl = np.asarray(pair["route_" + side], dtype=float)
            ax.plot(pl[:, 0], pl[:, 1], color="yellow", lw=ROUTE_LINE_WIDTH)
            ax.plot(*pl[0], "o", color="white", mec="black", ms=ENDPOINT_MARKER_SIZE)
            ax.plot(*pl[-1], "*", color="white", mec="black", ms=ENDPOINT_MARKER_SIZE + 4)
            ax.set_xlim(-1, 1)
            ax.set_ylim(1, -1)
            ax.set_axis_off()
            ax.set_title(name, fontsize=TITLE_FONT_SIZE + 2)
        _save_fig(fig, out / f"pair_{pair['id']}.png", cfg)
        key[str(pair["id"])] = {"left": pair["label_" + left], "right": pair["label_" + right]}
    key_path = out / "answer_key.json"
    key_path.write_text(json.dumps(key, sort_keys=True, indent=2), encoding="utf-8")
    return key_path
