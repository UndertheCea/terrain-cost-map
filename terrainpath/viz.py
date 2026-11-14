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
