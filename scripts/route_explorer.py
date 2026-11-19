"""Interactive route page for one VLM site: drag start and goal, see three A* routes.

The page (``<root>/<site>/route_explorer.html``) is self-contained (about 6 MB): the VLM cost,
obstacle map, clearance and height are embedded, and A* runs in the browser with the same edge
rule and heuristic as ``terrainpath.expert.weighted_astar``. Three cell costs: the raw VLM cost;
the raw cost with obstacles blocked; 1 + w * VLM with obstacles blocked (w on a slider). A
keep-out margin slider blocks cells near obstacles for the last two. Backgrounds: shaded
height, satellite colour, VLM cost.

Three reference queries are planned here in Python (``weighted_astar``, w = 4, no margin); the
page shows the Python costs beside its own for them, as a check on the browser planner.
No network.

    uv run python scripts/route_explorer.py UCSD_04 [more sites ...]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from terrainpath.expert import weighted_astar  # noqa: E402

CELL = 0.05
TEMPLATE = Path(__file__).with_name("route_explorer_template.html")


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _png(img: np.ndarray) -> str:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    plt.imsave(buf, img, format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build(site: str, map_dir: Path, vlm_dir: Path, out: Path) -> list[dict]:
    """Write the page; returns the reference queries with their Python costs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource

    cost = np.load(vlm_dir / "cost_vlm.npy").astype(np.float32)
    obs = np.load(map_dir / "obstacle.npy").astype(bool)
    height = np.load(map_dir / "height.npy").astype(np.float32)
    field = np.load(map_dir / "field.npy").astype(np.float32)
    rgb = np.load(map_dir / "rgb.npy")
    h, w = cost.shape

    hmin, hmax = float(height.min()), float(height.max())
    shaded = LightSource(azdeg=315, altdeg=45).shade(
        height, cmap=plt.get_cmap("gist_earth"), vert_exag=3, dx=CELL, dy=CELL, blend_mode="soft",
        vmin=hmin - 0.3 * (hmax - hmin), vmax=hmax)

    free = np.argwhere(~obs)
    rng = np.random.default_rng(0)
    c64 = cost.astype(np.float64)
    variants = {"m1": c64, "m2": np.where(obs, np.inf, c64), "m3": np.where(obs, np.inf, 1 + 4 * c64)}
    refs = []
    for _ in range(3):
        s, g = free[rng.integers(len(free))], free[rng.integers(len(free))]
        py = {}
        for key, cm in variants.items():
            r = weighted_astar(cm, s, g, CELL)
            py[key] = None if r is None else {
                "cost": r[1], "length": float(np.sum(np.hypot(*np.diff(r[0], axis=0).T)) * CELL)}
        refs.append({"start": [int(s[0]), int(s[1])], "goal": [int(g[0]), int(g[1])], "py": py})

    data = {
        "H": h, "W": w, "cell": CELL, "hmin": hmin,
        "cost": _b64(cost.astype("<f4")),
        "obs": _b64(obs.astype(np.uint8)),
        "field_cm": _b64(np.round(np.clip(field, 0, 2.55) * 100).astype(np.uint8)),
        "height_mm": _b64(np.round((height - hmin) * 1000).astype("<u2")),
        "bg": {"height": _png(shaded[..., :3]),
               "cost": _png(plt.get_cmap("viridis")(np.clip(cost, 0, 1))[..., :3]),
               "rgb": _png(rgb)},
        "refs": refs,
    }
    page = TEMPLATE.read_text(encoding="utf-8").replace("__SITE__", site)
    page = page.replace("/*__DATA__*/null", json.dumps(data))
    out.write_text(page, encoding="utf-8")
    return refs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("sites", nargs="+", help="site names, folders under --root")
    p.add_argument("--root", default="data/vlm_function", help="folder of VLM results, one per site")
    p.add_argument("--candidates", default="data/kart10/candidates", help="folder of candidate map rasters")
    args = p.parse_args()
    for site in args.sites:
        vlm_dir = Path(args.root) / site
        map_dir = next(d for d in (Path(args.candidates) / site).iterdir() if (d / "obstacle.npy").exists())
        out = vlm_dir / "route_explorer.html"
        build(site, map_dir, vlm_dir, out)
        print(f"{site}: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
