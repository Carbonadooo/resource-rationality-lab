"""Box plot of thinking tokens per answer for AND and AND_OR (figure.png).

Usage, from this folder or the repository root:
    python3 plot.py
Requires pandas and matplotlib.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
BUDGET = 6144

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110, "font.size": 10})
d = pd.read_csv(HERE / "results.csv")
gates = ["and", "and_or"]

fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
ax.boxplot([d[d.gate == g].thinking_tokens for g in gates], widths=.5,
           medianprops=dict(color="black"), boxprops=dict(color="black"),
           whiskerprops=dict(color="black"), capprops=dict(color="black"))
ax.axhline(BUDGET, color="black", ls="--", lw=1)
ax.text(2.45, BUDGET, "budget", ha="right", va="bottom", fontsize=8)
ax.set_xticks([1, 2], [f"{g.upper()}\nn = {(d.gate == g).sum()}" for g in gates])
ax.set(ylabel="Thinking tokens per answer", ylim=(0, BUDGET * 1.1))
fig.savefig(HERE / "figure.png", dpi=150)
print(f"Saved {HERE / 'figure.png'}")
