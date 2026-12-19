"""Stepwise stopping and cumulative accuracy by purchases at price 2 (figure.png).

Usage, from this folder or the repository root:
    python3 plot.py
Requires pandas and matplotlib.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

HERE = Path(__file__).resolve().parent
MAX_PURCHASES = 14
STYLES = {  # policy: (color, line style, marker)
    "Immediate maximum a posteriori guess": ("0.6", "-", "o"),
    "Early stop": ("0.35", "-", "s"),
    "Bayes-optimal DP": ("black", "-", "X"),
    "Qwen3-4B direct": ("black", "--", "*"),
}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110,
                     "font.size": 10, "axes.titlelocation": "left"})
d = pd.read_csv(HERE / "results.csv")
depths = range(MAX_PURCHASES + 1)


def profile(group):
    # Share of games stopped, and share answered correctly (credit), by each purchase count.
    by_depth = group.groupby("purchases").credit.agg(["size", "sum"]).reindex(depths, fill_value=0)
    return by_depth["size"].cumsum() / len(group), by_depth["sum"].cumsum() / len(group)


fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True, sharey=True, layout="constrained")
for row, gate in zip(axes, ("and", "and_or")):
    for policy, (color, ls, marker) in STYLES.items():
        stopped, correct = profile(d[(d.gate == gate) & (d.policy == policy)])
        for ax, y in zip(row, (stopped, correct)):
            ax.step(depths, y, where="post", color=color, ls=ls, marker=marker, ms=5, lw=1.6, label=policy)
    row[0].set_ylabel(f"{gate.upper()}\nshare of games")
    for ax in row:
        ax.set(xticks=list(depths), ylim=(-.03, 1.04), xlim=(-.2, MAX_PURCHASES + .2))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
axes[0, 0].set_title("Stopped by this purchase count")
axes[0, 1].set_title("Correct by this purchase count")
for ax in axes[1]:
    ax.set_xlabel("Purchases (additional observations) · price 2")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
fig.savefig(HERE / "figure.png", dpi=150)
print(f"Saved {HERE / 'figure.png'}")
