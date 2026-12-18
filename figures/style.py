"""Shared figure style for the CogSci paper (pdfLaTeX, Times body text).

Standard seaborn "paper" theme with the "ticks" style and seaborn's colorblind
palette (Okabe-Ito based), Times to match cogsci.sty, black text and axes,
ordinary legends and capped 95% error bars.

Encoding used in every figure:
- color = model identity (palette slot 0 Qwen3-4B, slot 1 Qwen3.5-9B, gray for
  outside models), black = Bayesian optimal policy, gray = chance/reference;
- marker fill = mode (hollow = direct answer, filled = thinking);
- intervals are 95% (bootstrap over puzzles, or Wilson for pooled proportions).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

OUT = Path(__file__).resolve().parent / "out"

COLUMN = 3.25      # CogSci single-column width, inches
FULL = 6.875       # two-column width

PALETTE = sns.color_palette("colorblind")
INK = "black"
INK2 = "black"
REF = "0.55"
COLORS = {
    "Qwen3-4B": PALETTE[0],
    "Qwen3.5-9B": PALETTE[1],
    "Optimal": "black",
    "Myopic": PALETTE[7],
    "Random": REF,
    "external": PALETTE[7],
    "gain": PALETTE[2],
    "loss": PALETTE[3],
}


def setup():
    sns.set_theme(context="paper", style="ticks", palette="colorblind", font="serif", rc={
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.0, "lines.markersize": 4, "errorbar.capsize": 2,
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


def points(ax, df, x, xs, y="purchases", offset=0.0, label=None, color="black", marker="o",
           filled=True, cluster="experiment_id"):
    """Seaborn-pointplot look (joined means, capped 95% bootstrap bars over puzzles),
    using the fast vectorized cluster bootstrap above."""
    stats = [boot_mean(df[df[x] == v], y, cluster) for v in xs]
    pos = np.arange(len(xs)) + offset
    m = np.array([s[0] for s in stats])
    err = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])
    ax.errorbar(pos, m, yerr=err, color=color, marker=marker, mfc=color if filled else "white",
                mec=color, mew=0.9, ms=4, lw=1.0, elinewidth=0.8, capsize=2, label=label)
    ax.set_xticks(np.arange(len(xs)), [str(v) for v in xs])
    ax.set_xlim(-0.5, len(xs) - 0.5)
    return m
