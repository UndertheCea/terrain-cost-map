"""Read a generator site folder (implementation.md 7.2). Writes nothing.

Folder layout: ``<site>/<site>.world`` (or ``model.sdf``), ``<site>/mesh/height_map.png``,
``<site>/mesh/aerial.png``. All data here is unscaled (generator metres).
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class SiteError(ValueError):
    """Any clear failure while reading a site folder."""


# --------------------------------------------------------------------------- world file

def _sizes_in_file(path: Path):
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise SiteError(f"cannot parse {path} as XML: {exc}") from exc
    for hm in root.iter("heightmap"):
        for child in hm:
            if child.tag == "size":
                nums = (child.text or "").split()
                if len(nums) == 3:
                    try:
                        vals = tuple(float(v) for v in nums)
                    except ValueError:
                        continue
                    if all(math.isfinite(v) for v in vals):
                        return vals
    return None


def find_heightmap_size(site_folder) -> tuple[float, float, float]:
    """(east-west m, north-south m, height range m) from model.sdf or *.world."""
    folder = Path(site_folder)
    candidates = []
    if (folder / "model.sdf").is_file():
        candidates.append(folder / "model.sdf")
    if folder.is_dir():
        candidates += sorted(folder.glob("*.world"))
    if not candidates:
        raise SiteError(f"site folder {folder}: no model.sdf or *.world file found")
    for path in candidates:
        found = _sizes_in_file(path)
        if found is not None:
            return found
    names = ", ".join(p.name for p in candidates)
    raise SiteError(f"site folder {folder}: no <heightmap> with a three-number <size> in {names}")


# --------------------------------------------------------------------------- images

def _png_header(path: Path) -> tuple[int, int]:
    """(bit depth, colour type) from the IHDR chunk."""
    with open(path, "rb") as f:
        head = f.read(26)
    if len(head) < 26 or head[:8] != _PNG_SIGNATURE:
        raise SiteError(f"{path} is not a PNG file")
    return head[24], head[25]


def read_height_png(path) -> tuple[np.ndarray, int]:
    """Grayscale PNG -> (float64 array in [0, 1], bit depth). Divides by 2**bits - 1 (A1)."""
    path = Path(path)
    if not path.is_file():
        raise SiteError(f"height map not found: {path}")
    bits, ctype = _png_header(path)
    if ctype not in (0, 4):
        raise SiteError(f"{path} is not a grayscale PNG (colour type {ctype})")
    if bits not in (8, 16):
        raise SiteError(f"{path}: unsupported bit depth {bits} (need 8 or 16)")
    if ctype == 4 and bits == 16:
        raise SiteError(f"{path}: 16-bit gray+alpha PNG cannot be read without losing precision")
    with Image.open(path) as img:
        img.load()
        if img.mode == "LA":
            img = img.getchannel(0)
        if img.mode not in ("L", "I;16", "I;16L", "I;16B", "I"):
            raise SiteError(f"{path}: unexpected image mode {img.mode}")
        arr = np.asarray(img)
    if arr.ndim != 2:
        raise SiteError(f"{path} is not a single-channel image")
    if arr.shape[0] != arr.shape[1]:
        raise SiteError(f"height map {path} is not square: {arr.shape[1]} x {arr.shape[0]} pixels")
    return arr.astype(np.float64) / float(2 ** bits - 1), bits


def read_aerial_png(path, max_image_pixels) -> np.ndarray:
    """Colour PNG -> uint8 [H, W, 3]. Pillow's size guard is raised for this read only."""
    path = Path(path)
    if not path.is_file():
        raise SiteError(f"aerial image not found: {path}")
    old = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = int(max_image_pixels)
    try:
        with Image.open(path) as img:
            img.load()
            if img.mode != "RGB":
                img = img.convert("RGB")
            return np.array(img, dtype=np.uint8)
    except Image.DecompressionBombError as exc:
        raise SiteError(f"aerial image {path} exceeds site.max_image_pixels ({max_image_pixels})") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = old


# --------------------------------------------------------------------------- raw site

@dataclass(frozen=True)
class RawSite:
    name: str
    folder: str
    height_m: np.ndarray  # float64 [side, side], metres (A1)
    height_bit_depth: int
    aerial: np.ndarray  # uint8 [S, S, 3]
    extent_ew_m: float
    extent_ns_m: float
    height_range_m: float

    @property
    def height_side(self) -> int:
        return int(self.height_m.shape[0])

    @property
    def height_mpp_ew(self) -> float:
        return self.extent_ew_m / (self.height_side - 1)

    @property
    def height_mpp_ns(self) -> float:
        return self.extent_ns_m / (self.height_side - 1)

    @property
    def aerial_side(self) -> int:
        return int(self.aerial.shape[0])

    @property
    def aerial_mpp(self) -> float:
        return max(self.extent_ew_m, self.extent_ns_m) / self.aerial_side

    @property
    def aerial_real_cols(self) -> int:
        return min(self.aerial_side, math.ceil(self.extent_ew_m / self.aerial_mpp - 1e-9))

    @property
    def aerial_real_rows(self) -> int:
        return min(self.aerial_side, math.ceil(self.extent_ns_m / self.aerial_mpp - 1e-9))


def load_raw_site(site_folder, cfg) -> RawSite:
    folder = Path(site_folder)
    if not folder.is_dir():
        raise SiteError(f"site folder not found: {folder}")
    ew, ns, hr = find_heightmap_size(folder)
    hpath = folder / "mesh" / "height_map.png"
    apath = folder / "mesh" / "aerial.png"
    if not hpath.is_file():
        raise SiteError(f"site {folder}: missing mesh/height_map.png")
    if not apath.is_file():
        raise SiteError(f"site {folder}: missing mesh/aerial.png")
    h01, bits = read_height_png(hpath)
    aerial = read_aerial_png(apath, cfg.site.max_image_pixels)
    if aerial.shape[0] != aerial.shape[1]:
        raise SiteError(f"aerial image {apath} is not square: {aerial.shape[1]} x {aerial.shape[0]} pixels")
    if h01.shape[0] < 2:
        raise SiteError(f"height map {hpath} is too small")
    return RawSite(
        name=folder.name, folder=os.fspath(folder), height_m=h01 * hr, height_bit_depth=bits,
        aerial=aerial, extent_ew_m=ew, extent_ns_m=ns, height_range_m=hr,
    )


def describe_raw_site(raw: RawSite) -> dict:
    """Plain JSON-able summary, printed by the runner and saved in the metadata."""
    return {
        "name": raw.name,
        "extent_ew_m": float(raw.extent_ew_m),
        "extent_ns_m": float(raw.extent_ns_m),
        "height_range_m": float(raw.height_range_m),
        "height_side_px": raw.height_side,
        "height_bit_depth": int(raw.height_bit_depth),
        "height_m_per_px_ew": float(raw.height_mpp_ew),
        "height_m_per_px_ns": float(raw.height_mpp_ns),
        "aerial_side_px": raw.aerial_side,
        "aerial_m_per_px_ew": float(raw.aerial_mpp),
        "aerial_m_per_px_ns": float(raw.aerial_mpp),
        "aerial_real_cols_px": raw.aerial_real_cols,
        "aerial_real_rows_px": raw.aerial_real_rows,
        "aerial_padding_cols_px": raw.aerial_side - raw.aerial_real_cols,
        "aerial_padding_rows_px": raw.aerial_side - raw.aerial_real_rows,
    }
