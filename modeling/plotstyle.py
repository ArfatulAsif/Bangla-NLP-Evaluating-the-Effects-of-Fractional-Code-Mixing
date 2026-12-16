"""Shared matplotlib style: validated reference palette, thin marks, hairline chrome.

Colour jobs
* categorical (identity)  -> models / views, fixed slot order, never cycled
* ordinal (ordered tiers)  -> single blue ramp, light -> dark
* diverging (polarity)     -> blue (anchor, Delta>0) <-> gray <-> red (noise, Delta<0)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#9c9c9c"  # baselines / reference marks

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLORS = {"nllb600m": SLOTS[0], "banglat5": SLOTS[1], "byt5small": SLOTS[2], "copy": NEUTRAL}
MODEL_MARKERS = {"nllb600m": "o", "banglat5": "s", "byt5small": "^", "copy": "D"}

BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
# ordinal steps (start no lighter than step 250 on a light surface)
TIER_COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
BIN_COLORS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fe"] + BLUE_RAMP)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#ec4647", "#f3a3a3", "#efefef", "#9dc8f7", "#1b64be"])  # neg -> pos
ANCHOR_COLOR = "#1b64be"  # Delta > 0  (English helps)
NOISE_COLOR = "#dc3c3d"   # Delta < 0  (English hurts)


def apply():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "grid.linestyle": "-", "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK2,
        "lines.linewidth": 2.0, "lines.markersize": 6, "savefig.dpi": 160, "savefig.bbox": "tight",
        "figure.dpi": 110,
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def subtitle(ax, text):
    ax.text(0, 1.015, text, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom", ha="left")


def fig_head(fig, title, sub=None, y=1.02):
    """Figure title + subtitle stacked above the plot area, spaced in inches so they never collide
    (savefig uses bbox_inches='tight', so text above y = 1 is kept)."""
    h = fig.get_size_inches()[1]
    base = y + 0.06 / h
    if sub:
        fig.text(0.01, base, sub, ha="left", va="bottom", fontsize=9, color=INK2)
        base += (0.27 + 0.17 * sub.count("\n")) / h
    fig.text(0.01, base, title, ha="left", va="bottom", fontsize=12.5, fontweight="semibold", color=INK)
