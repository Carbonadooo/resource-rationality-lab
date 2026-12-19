"""Shared typography and puzzle-bootstrap intervals for the paper figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

OUT = Path(__file__).resolve().parent / "out"

COLUMN = 3.25      # CogSci single-column width, inches
FULL = 6.875       # two-column width

PALETTE = sns.color_palette("colorblind")
REF = "0.55"
COLORS = {
    "Qwen3-4B": PALETTE[0],
    "gain": PALETTE[2],
    "loss": PALETTE[3],
}


def setup():
    """Nature-style figures: Helvetica 7 pt, thin despined axes, bold lowercase panel letters."""
    sns.set_theme(context="paper", style="ticks", palette="colorblind", font="sans-serif", rc={
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic",
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "legend.title_fontsize": 6.5,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.0, "lines.markersize": 3.5, "errorbar.capsize": 1.5,
        "legend.frameon": False, "figure.dpi": 150,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType so text stays text
    })


def letter(ax, l, x=-0.28, y=1.04):
    """Bold lowercase panel letter at the top-left, outside the axes (Nature convention)."""
    ax.text(x, y, l, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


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
