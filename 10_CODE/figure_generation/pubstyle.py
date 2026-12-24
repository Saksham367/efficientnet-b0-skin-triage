"""Publication figure style (static print figures) + simple box-and-arrow diagram helper.

Categorical colours follow a CVD-validated 8-slot order; assign slots in fixed order, never cycle.
Every figure is written as PDF (vector, for LaTeX), SVG (vector) and PNG (600 dpi, for Word).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#9a9893"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def apply():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "axes.facecolor": "white",
    })


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=600 if ext == "png" else None)
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="#eef4fc", ec="#2a78d6", fs=7.5, bold=False, tc=INK, rounding=0.02):
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0.004,rounding_size={rounding}",
                       fc=fc, ec=ec, lw=0.9)
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal",
            wrap=True, linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, a, b, color=INK2, style="-|>", lw=0.9, rad=0.0, ls="-"):
    """Arrow from box a to box b (boxes as returned by box()); attaches to the nearest edges."""
    (x1, y1, w1, h1), (x2, y2, w2, h2) = a, b
    dx, dy = x2 - x1, y2 - y1
    if abs(dx) * (h1 + h2) > abs(dy) * (w1 + w2):
        s = (x1 + (w1 / 2 if dx > 0 else -w1 / 2), y1); e = (x2 - (w2 / 2 if dx > 0 else -w2 / 2), y2)
    else:
        s = (x1, y1 + (h1 / 2 if dy > 0 else -h1 / 2)); e = (x2, y2 - (h2 / 2 if dy > 0 else -h2 / 2))
    ax.add_patch(FancyArrowPatch(s, e, arrowstyle=style, mutation_scale=8, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def canvas(w_in, h_in):
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax
