"""Shared figure style for the CogSci paper (pdfLaTeX, Times body text).

Encoding used in every figure, so a reader learns it once:
- color = model identity (Qwen3-4B blue, Qwen3.5-9B orange, outside models gray),
  black = Bayesian optimal policy, mid-gray = chance or other references;
- marker fill = mode (hollow = direct answer, filled = thinking);
- intervals are 95% (bootstrap over puzzles, or Wilson for pooled proportions).
Colors are slots 1-2 of the validated reference palette (colorblind-safe pair).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"

COLUMN = 3.25      # CogSci single-column width, inches
FULL = 6.875       # two-column width

INK = "#191919"
INK2 = "#666666"
GRID = "#e4e4e4"
REF = "#9a9a9a"
COLORS = {
    "Qwen3-4B": "#257de0",
    "Qwen3.5-9B": "#f47230",
    "Optimal": INK,
    "Myopic": "#7a7a7a",
    "Random": REF,
    "external": "#7a7a7a",
}


def setup():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "lines.linewidth": 1.4, "lines.markersize": 4.5,
        "legend.frameon": False, "figure.dpi": 150,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType so text stays text
    })


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    return OUT / f"{name}.pdf"


def boot_mean(df: pd.DataFrame, col: str, cluster: str = "experiment_id", n: int = 2000, seed: int = 0):
    """Mean and 95% percentile interval, resampling whole puzzles."""
    groups = df.groupby(cluster)[col].agg(["sum", "count"])
    s, c = groups["sum"].to_numpy(float), groups["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n, len(s)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), *np.percentile(means, [2.5, 97.5])


def wilson(k: float, n: float, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, centre - half, centre + half


def marker(color, filled, **kw):
    return dict(marker=kw.pop("marker", "o"), markerfacecolor=color if filled else "white",
                markeredgecolor=color, markeredgewidth=1.0, color=color, **kw)
