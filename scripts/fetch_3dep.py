"""Fetch a square of USGS 3DEP bare-earth elevation and write it as a site folder.

    uv run python scripts/fetch_3dep.py NAME LAT LON [--side-m 2048] [--pixel-m 1.0] [--aim]

Writes ``sites/NAME/dem.tif`` (float32 metres, north up, row 0 north) and ``sites/NAME/dem.json``
(where it is and where it came from). ``terrainpath.site`` reads that pair as a site with no aerial
image. The data is the USGS 3D Elevation Program's dynamic image service, public domain, no key:
https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer

The square is cut in the UTM zone of its centre, so pixels are square metres on the ground. The
image has ``side / pixel + 1`` samples a side with the outer ones on the square's edges, the layout
the pipeline's height maps use (samples at the corners of a mesh).

With ``--aim`` the point is only a hint: a coarse square 2.5 times as wide is fetched first and the
site is cut where its share of steep ground is nearest ``AIM_TARGET_SHARE``, so the square holds
hazards without being mostly blocked (``aim``).

This and ``scripts/build_places.py`` are the only parts of the project that use the network; the
pipeline itself never does.
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

SERVICE = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
MAX_SIDE_PX = 8000          # the service's limit
NODATA = -9999.0
RETRIES = 3

AIM_FACTOR = 2.5            # the coarse square's side over the site's
AIM_PIXEL_M = 4.0
AIM_SLOPE_DEG = 15.0        # "steep" on the coarse square; 4 m samples flatten what 1 m samples show
AIM_TARGET_SHARE = 0.12
AIM_STRIDE_PX = 32


def utm_zone(lon: float) -> int:
    return int(math.floor((lon + 180.0) / 6.0)) + 1


def to_utm(lat: float, lon: float, zone: int) -> tuple[float, float]:
    """Easting and northing in metres (northern hemisphere), GRS80, by the Krueger series."""
    a, f = 6378137.0, 1 / 298.257222101
    k0, e0 = 0.9996, 500000.0
    n = f / (2 - f)
    big_a = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    al = (n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16, 13 * n ** 2 / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240)
    phi, lam = math.radians(lat), math.radians(lon - (zone * 6 - 183))
    s = 2 * math.sqrt(n) / (1 + n)
    t = math.sinh(math.atanh(math.sin(phi)) - s * math.atanh(s * math.sin(phi)))
    xi, eta = math.atan2(t, math.cos(lam)), math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
    e = e0 + k0 * big_a * (eta + sum(al[j] * math.cos(2 * (j + 1) * xi) * math.sinh(2 * (j + 1) * eta) for j in range(3)))
    nn = k0 * big_a * (xi + sum(al[j] * math.sin(2 * (j + 1) * xi) * math.cosh(2 * (j + 1) * eta) for j in range(3)))
    return e, nn


def _get(url: str, timeout: float) -> bytes:
    last = None
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(15.0 * attempt)                    # the service recovers within a minute or so
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "terrainpath-fetch"})
            deadline = time.monotonic() + 2 * timeout     # the socket timeout alone lets a trickle run for hours
            chunks = []
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        return b"".join(chunks)
                    chunks.append(chunk)
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"download took longer than {2 * timeout:g} s")
        except Exception as exc:  # noqa: BLE001  the service times out now and then
            last = exc
    raise RuntimeError(f"no answer from the elevation service after {RETRIES} tries: {last}")


def best_resolution_m(lat: float, lon: float, timeout: float = 90.0) -> float:
    """The finest elevation data the service lists at a point, in metres a sample; inf for none.

    Read from the service's catalogue of source rasters (their ``LowPS``, the cell size each was
    made at), which answers in seconds; its ``getSamples`` gives the same but often times out.
    """
    url = SERVICE + "/query?" + urllib.parse.urlencode(
        {"geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": 4326,
         "spatialRel": "esriSpatialRelIntersects", "outFields": "Name,LowPS,Category",
         "returnGeometry": "false", "f": "json"})
    feats = json.loads(_get(url, timeout)).get("features") or []
    res = [float(f["attributes"]["LowPS"]) for f in feats
           if f["attributes"].get("Category") == 1 and f["attributes"].get("LowPS") is not None]
    return min(res) if res else float("inf")


def export(e: float, n: float, epsg: int, side_m: float, pixel_m: float, timeout: float = 300.0):
    """(heights, request url, bytes received, south-west corner) of the square centred on (e, n)."""
    x0, y0 = round(e - side_m / 2), round(n - side_m / 2)
    px = int(round(side_m / pixel_m)) + 1
    if px > MAX_SIDE_PX:
        raise RuntimeError(f"{px} samples a side is over the service's limit of {MAX_SIDE_PX}; raise --pixel-m")
    half = pixel_m / 2
    bbox = (x0 - half, y0 - half, x0 + side_m + half, y0 + side_m + half)   # pixel centres on the mesh corners
    query = {"bbox": ",".join(f"{v:.3f}" for v in bbox), "bboxSR": epsg, "imageSR": epsg, "size": f"{px},{px}",
             "format": "tiff", "pixelType": "F32", "noData": NODATA,
             "interpolation": "RSP_BilinearInterpolation", "f": "image"}
    url = SERVICE + "/exportImage?" + urllib.parse.urlencode(query)
    data = _get(url, timeout)
    with Image.open(io.BytesIO(data)) as img:
        dem = np.array(img, dtype=np.float32)
    if dem.shape != (px, px):
        raise RuntimeError(f"the service returned {dem.shape}, expected {(px, px)}")
    return dem, url, len(data), (x0, y0)


def steep_share_windows(dem: np.ndarray, pixel_m: float, win_px: int, stride_px: int, slope_deg: float):
    """(share of steep samples, share of missing samples) for every window, by its top-left sample."""
    known = dem > NODATA + 1
    gy, gx = np.gradient(np.where(known, dem, 0.0).astype(np.float64), pixel_m)
    steep = (np.degrees(np.arctan(np.hypot(gx, gy))) > slope_deg) & known

    def shares(m):
        c = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int64)
        c[1:, 1:] = m.cumsum(0).cumsum(1)
        r = np.arange(0, m.shape[0] - win_px + 1, stride_px)
        q = np.arange(0, m.shape[1] - win_px + 1, stride_px)
        return (c[r + win_px][:, q + win_px] - c[r][:, q + win_px] - c[r + win_px][:, q] + c[r][:, q]) / win_px ** 2

    return shares(steep), shares(~known)


def aim(lat: float, lon: float, side_m: float):
    """Where to cut the site near (lat, lon): the UTM centre of the ``side_m`` square, within a coarse
    square ``AIM_FACTOR`` times as wide, whose share of steep ground is nearest ``AIM_TARGET_SHARE``
    and that has no missing samples; nearest the hint among equals. Returns (e, n, info)."""
    zone = utm_zone(lon)
    epsg = 26900 + zone
    e, n = to_utm(lat, lon, zone)
    unit = AIM_PIXEL_M * AIM_STRIDE_PX
    big = math.ceil(side_m * AIM_FACTOR / unit) * unit
    dem, _, nbytes, (x0, y0) = export(e, n, epsg, big, AIM_PIXEL_M)
    win = int(round(side_m / AIM_PIXEL_M))
    steep, missing = steep_share_windows(dem, AIM_PIXEL_M, win, AIM_STRIDE_PX, AIM_SLOPE_DEG)
    rows, cols = np.mgrid[0:steep.shape[0], 0:steep.shape[1]]
    mid = (steep.shape[0] - 1) / 2
    score = (np.abs(steep - AIM_TARGET_SHARE) + 1e-4 * np.hypot(rows - mid, cols - mid)
             + np.where(missing > 0, 10.0, 0.0))
    i, j = np.unravel_index(int(score.argmin()), score.shape)
    ce = x0 + (j * AIM_STRIDE_PX + win / 2) * AIM_PIXEL_M
    cn = y0 + big - (i * AIM_STRIDE_PX + win / 2) * AIM_PIXEL_M          # row 0 is north
    info = {"hint_lat_lon": [lat, lon], "coarse_side_m": big, "coarse_pixel_m": AIM_PIXEL_M,
            "steep_share_coarse": float(steep[i, j]),
            "steep_share_coarse_range": [float(steep.min()), float(steep.max())],
            "missing_share": float(missing[i, j]), "moved_m": [float(ce - e), float(cn - n)],
            "coarse_bytes": nbytes}
    return ce, cn, info


def fetch_site(name: str, lat: float, lon: float, side_m: float = 2048.0, pixel_m: float = 1.0,
               sites_dir="sites", aimed: bool = False) -> dict:
    """Fetch one site into ``sites_dir/name`` and return its ``dem.json`` content."""
    folder = Path(sites_dir) / name
    if (folder / "dem.tif").exists():
        raise FileExistsError(f"{folder / 'dem.tif'} exists already; remove it to fetch again")
    zone = utm_zone(lon)
    epsg = 26900 + zone                                   # NAD83 / UTM zone N
    info = None
    if aimed:
        e, n, info = aim(lat, lon, side_m)
    else:
        e, n = to_utm(lat, lon, zone)
    dem, url, nbytes, (x0, y0) = export(e, n, epsg, side_m, pixel_m)
    good = dem[dem > NODATA + 1]
    if not good.size:
        raise RuntimeError("the square holds no heights")
    gy, gx = np.gradient(dem.astype(np.float64), pixel_m)
    meta = {"source": "USGS 3D Elevation Program (3DEP), bare-earth DEM, dynamic image service",
            "service": SERVICE, "request": url, "fetched": datetime.date.today().isoformat(),
            "hint_lat_lon": [lat, lon], "centre_utm_m": [float(e), float(n)], "epsg": epsg,
            "origin_nw_m": [x0, y0 + side_m], "extent_ew_m": side_m, "extent_ns_m": side_m,
            "pixel_m": pixel_m, "samples_per_side": int(dem.shape[0]), "nodata": NODATA,
            "share_nodata": float(1 - good.size / dem.size),
            "height_min_m": float(good.min()), "height_max_m": float(good.max()),
            "share_steeper_than_20_deg": float(np.mean(np.degrees(np.arctan(np.hypot(gx, gy))) > 20.0)),
            "bytes": nbytes}
    if info is not None:
        meta["aim"] = info
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(dem, mode="F").save(folder / "dem.tif", compression="tiff_deflate")
    with open(folder / "dem.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta, indent=2) + "\n")
    return meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("name")
    p.add_argument("lat", type=float)
    p.add_argument("lon", type=float)
    p.add_argument("--side-m", type=float, default=2048.0)
    p.add_argument("--pixel-m", type=float, default=1.0)
    p.add_argument("--sites-dir", default="sites")
    p.add_argument("--aim", action="store_true", help="treat LAT LON as a hint and cut where the ground is mixed")
    args = p.parse_args(argv)
    try:
        meta = fetch_site(args.name, args.lat, args.lon, args.side_m, args.pixel_m, args.sites_dir, args.aim)
    except (FileExistsError, RuntimeError) as exc:
        raise SystemExit(str(exc))
    print(f"{args.name}: {meta['samples_per_side']} samples a side of {args.pixel_m:g} m, "
          f"heights {meta['height_min_m']:.1f} to {meta['height_max_m']:.1f} m, "
          f"no data {meta['share_nodata']:.2%}, steeper than 20 deg {meta['share_steeper_than_20_deg']:.1%}, "
          f"download {meta['bytes'] / 1e6:.1f} MB -> {Path(args.sites_dir) / args.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
