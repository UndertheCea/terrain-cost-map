"""Draw the figures used by TERRAIN_DATA.md into docs/terrain_data/ (run from the project folder).

    uv run python scripts/make_terrain_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Polygon

OUT = Path("docs/terrain_data")
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED = "#222222", "#777777"
GREEN, RED, AMBER, BLUE = "#6fae5a", "#c81e4a", "#f59e0b", "#3b6fb6"


def scale_footprint():
    """One place, the 1/10 map cut from it, and the kart (not shrunk) on the map's own 5 cm cells."""
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1, 1]})
    kw, kl = 0.43, 0.70          # kart width (rules) and rough length (40 x 70 cm class), m at kart scale

    # a) the place and the map cut from it (real ground)
    side = 2048
    a1.add_patch(Rectangle((-side / 2, -side / 2), side, side, fc="#eef1ec", ec=INK, lw=1.2))
    a1.add_patch(Rectangle((-160, -160), 320, 320, fc="none", ec=RED, lw=2.2))
    a1.annotate("one map:\n320 m of real ground\n= 32 m at 1/10", xy=(160, 160), xytext=(420, 520), fontsize=10,
                color=RED, arrowprops=dict(arrowstyle="-", color=RED))
    a1.text(0, side / 2 - 60, "one place: 2048 m of real ground", ha="center", va="top", fontsize=10)
    a1.set_xlim(-side / 2 - 30, side / 2 + 30)
    a1.set_ylim(-side / 2 - 30, side / 2 + 30)
    a1.set_title("a) a place, and one map cut from it", fontsize=11, loc="left")

    # b) the 32 m map with the kart and a car to scale
    m = 32.0
    a2.add_patch(Rectangle((0, 0), m, m, fc="#eef1ec", ec=RED, lw=2.2))
    a2.add_patch(Rectangle((m * 0.42, m * 0.42), kw, kl, fc=BLUE, ec="none"))
    a2.annotate("the kart, 0.43 m wide: not shrunk", xy=(m * 0.42 + kw / 2, m * 0.42 + kl), xytext=(m * 0.2, m * 0.72), fontsize=10, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE))
    a2.text(m / 2, -2.2, "32 m = 640 cells of 5 cm", ha="center", fontsize=10)
    a2.set_xlim(-2, m + 2)
    a2.set_ylim(-4, m + 2)
    a2.set_title("b) the 32 m map, kart drawn to scale", fontsize=11, loc="left")

    # c) cell level
    nx, ny = 16, 20
    cell = 0.05
    for i in range(nx + 1):
        a3.plot([i, i], [0, ny], color="#d8d8d8", lw=0.5)
    for j in range(ny + 1):
        a3.plot([0, nx], [j, j], color="#d8d8d8", lw=0.5)
    for i in range(0, nx + 1, 2):
        for j in range(0, ny + 1, 2):
            a3.plot(i, j, ".", color=MUTED, ms=3)
    a3.add_patch(Rectangle((2, 3), kw / cell, kl / cell, fc=BLUE, alpha=0.75, ec=INK))
    a3.text(2 + kw / cell / 2, 3 + kl / cell / 2, f"kart\n{kw / cell:.1f} cells wide\n{kw * 100:.0f} cm", ha="center",
            va="center", fontsize=9.5, color="white")
    a3.text(0, -1.6, "each square = one 5 cm cell (one pixel); dots = real 1 m elevation samples, 2 cells apart",
            fontsize=8.5, color=MUTED)
    a3.set_xlim(-0.5, nx + 0.5)
    a3.set_ylim(-2.5, ny + 1)
    a3.set_title("c) the same, cell by cell", fontsize=11, loc="left")

    for ax in (a1, a2, a3):
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("Scale 1/10: the terrain is shrunk, the kart is not", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "scale_footprint.png", dpi=130)
    plt.close(fig)


def scale_same_spot():
    """The same spot of the campus as a 32 m map at three scales (the stills already on disk)."""
    paths = [("data/kart_scales/UCSD_c4_1to1/UCSD/terrain_3d.png", "real size: 32 m of real ground"),
             ("data/kart10/candidates/UCSD_04/UCSD/terrain_3d.png", "1/10: 320 m of real ground")]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6))
    for ax, (p, title) in zip(axes, paths):
        ax.imshow(mpimg.imread(p))
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "scale_same_spot.png", dpi=110)
    plt.close(fig)


def kart_rules():
    """The three rules drawn on a profile of the ground, at kart scale."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    cell = 5  # cm

    ax = axes[0]
    x = np.arange(0, 11)
    h = np.where(x < 5, 0, 8.0)
    ax.step(x * cell, h, where="post", color=INK, lw=2)
    ax.fill_between(x * cell, h, -3, step="post", color="#ddd")
    ax.annotate("", xy=(27.5, 8), xytext=(27.5, 0), arrowprops=dict(arrowstyle="<->", color=RED))
    ax.text(29, 3.5, "more than\n6 cm", color=RED, fontsize=9, va="center")
    ax.annotate("", xy=(15, -2.2), xytext=(35, -2.2), arrowprops=dict(arrowstyle="<->", color=MUTED))
    ax.text(25, -5, "within 2 cells (10 cm)", ha="center", fontsize=8.5, color=MUTED)
    ax.set_title("step: ground jumps over 6 cm", fontsize=10.5, loc="left")
    ax.set_ylim(-7, 14)

    ax = axes[1]
    xs = np.array([0, 30, 70])
    ys = np.array([0, 0, 40 * np.tan(np.radians(20))])
    ax.plot(xs, ys, color=INK, lw=2)
    ax.fill_between(xs, ys, -3, color="#ddd")
    ax.plot([30, 70], [0, 0], color=MUTED, lw=1, ls="--")
    ax.text(52, 2, "20 degrees", color=AMBER, fontsize=10, ha="center", fontweight="bold")
    ax.set_title("slope: fitted plane steeper than 20 degrees", fontsize=10.5, loc="left")
    ax.set_ylim(-7, 24)

    ax = axes[2]
    ax.fill_between([0, 60], [-3, -3], [0, 0], color="#ddd")
    ax.plot([0, 60], [0, 0], color=INK, lw=2)
    ax.add_patch(Rectangle((0, 0), 6, 14, fc=RED, ec="none"))
    ax.text(3, 16.5, "obstacle", color=RED, fontsize=9, ha="center")
    ax.add_patch(Rectangle((6, 0), 21.5, 3, fc="#f5d77a", ec="none"))
    ax.add_patch(Rectangle((27.5, 0), 32.5, 3, fc=GREEN, ec="none", alpha=0.8))
    ax.text(16.8, 5, "within 21.5 cm:\ncentre does not fit", fontsize=8.5, ha="center")
    ax.text(43.5, 5, "centre fits", fontsize=9, ha="center", color="#2d6a1f")
    ax.add_patch(Rectangle((27.5, 4.5), 0, 0))
    ax.set_title("clearance: half the kart's width (43 cm / 2)", fontsize=10.5, loc="left")
    ax.set_ylim(-7, 20)

    for ax in axes:
        ax.set_xlim(0, 60)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(0.01, 0.01, "Drawn at kart scale, in cm. One cell is 5 cm.", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "kart_rules.png", dpi=150)
    plt.close(fig)


def scan_windows():
    """UCSD's 22 x 22 windows: which pass, which were picked, and what stride and window size mean."""
    s = json.load(open("data/kart10/scan/UCSD/scan.json"))
    cfg, w, stride = s["config"], s["config"]["window_cells"], s["config"]["stride_cells"]
    n = max(x["row"] for x in s["windows"]) // stride + 1
    fr = np.full((n, n), np.nan)
    ok = np.zeros((n, n), bool)
    for x in s["windows"]:
        fr[x["row"] // stride, x["col"] // stride] = x["free_share"]
        ok[x["row"] // stride, x["col"] // stride] = x["passes"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    im = ax.imshow(fr, cmap="Greens", vmin=0.3, vmax=1.0, origin="upper")
    rr, cc = np.nonzero(ok)
    ax.scatter(cc, rr, s=22, fc="none", ec=INK, lw=0.8, label="passes the limits")
    for p in s["picked"]:
        ax.scatter(p["col"] // stride, p["row"] // stride, s=150, marker="s", fc="none", ec=RED, lw=2)
    ax.scatter([], [], s=60, marker="s", fc="none", ec=RED, lw=2, label="picked as a candidate")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=9)
    ax.set_title(f"UCSD: every window's 'kart fits' share ({n} x {n} windows)", fontsize=10.5, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="share of the window where the kart's centre fits")

    ax = axes[1]
    side = s["grid_shape"][0]
    ax.add_patch(Rectangle((0, 0), side, side, fc="#f3f3f0", ec=INK))
    ax.add_patch(Rectangle((0, 0), w, w, fc="none", ec=BLUE, lw=2))
    ax.add_patch(Rectangle((stride, stride), w, w, fc="none", ec=AMBER, lw=2))
    ax.text(w + 60, 120, f"window: {w} cells = 32 m", fontsize=10, color=BLUE, va="center")
    ax.text(w + stride + 60, w + stride - 60, "next window, one stride on", fontsize=10, color=AMBER, va="center")
    ax.annotate("", xy=(stride, -70), xytext=(0, -70), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(stride / 2, -140, f"stride {stride} cells = 8 m", ha="center", fontsize=9)
    ax.text(side / 2, side * 0.62, f"place: {side} cells = 205 m (= {side} x 5 cm)\n"
            f"windows overlap by {(w - stride) / w:.0%}, {n} x {n} = {n * n} of them", ha="center", fontsize=10)
    ax.set_xlim(-60, side + 60)
    ax.set_ylim(side + 60, -260)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("how the windows are laid over the place", fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "scan_windows.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    scale_footprint()
    scale_same_spot()
    kart_rules()
    scan_windows()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
