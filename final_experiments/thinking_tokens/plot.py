"""Accuracy (direct vs thinking) and thinking tokens per answer, full-information control (figure.png).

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
BUDGET = 6144
GATES = ["and", "and_or"]
CHANCE = {"and": 1 / 6, "and_or": 1 / 4}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110,
                     "font.size": 10, "axes.titlelocation": "left"})
data = HERE.parents[1] / "data/qwen3-4b"
direct = pd.read_csv(data / "full/all16/results.csv")
thinking = pd.concat(
    [pd.read_csv(data / "pilot" / run / "results.csv") for run in ("all16-think", "all16-think-v2")],
    ignore_index=True,
)

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")

# Left: accuracy by mode and gate, with chance.
bars = [(f"Direct\n{g.upper()}\nn = {(direct.gate == g).sum()}", direct[direct.gate == g].correct.mean(), "0.8", g)
        for g in GATES]
bars += [(f"Thinking\n{g.upper()}\nn = {(thinking.gate == g).sum()}", thinking[thinking.gate == g].correct.mean(),
          "0.55", g) for g in GATES]
for i, (label, value, color, gate) in enumerate(bars):
    left.bar(i, value, width=.7, color=color, edgecolor="black")
    left.text(i, value + .02, f"{value:.0%}", ha="center")
    left.hlines(CHANCE[gate], i - .35, i + .35, color="black", ls=":", lw=2,
                label="Chance" if i == 0 else None)
left.set_xticks(range(len(bars)), [b[0] for b in bars])
left.set(ylim=(0, 1.1), ylabel="Accuracy", title="Accuracy")
left.yaxis.set_major_formatter(PercentFormatter(1))
left.legend(frameon=False, fontsize=8, loc="upper left")

# Right: thinking tokens per answer.
markers = {(True, False): dict(marker="o", facecolors="white", edgecolors="black", label="Correct, reasoning finished"),
           (True, True): dict(marker="^", facecolors="white", edgecolors="black", label="Correct, answer forced"),
           (False, False): dict(marker="o", facecolors="black", edgecolors="black", label="Wrong, reasoning finished"),
           (False, True): dict(marker="^", facecolors="black", edgecolors="black", label="Wrong, answer forced")}
for x, gate in enumerate(GATES):
    g = thinking[thinking.gate == gate].reset_index(drop=True)
    forced = g.forced_answers > 0
    for (correct, is_forced), style in markers.items():
        part = g[(g.correct == correct) & (forced == is_forced)]
        if part.empty:
            continue
        # Forced answers all sit at the budget: spread them horizontally, correct to the left, wrong to the right.
        rank = pd.Series(range(len(part)), index=part.index)
        spread = ((rank * .04 + .05) * (1 if not correct else -1)) if is_forced else (part.index % 7 - 3) * .03
        right.scatter(x + spread, part.thinking_tokens, s=40, linewidths=.8, zorder=3,
                      **{k: v for k, v in style.items() if k != "label"},
                      label=style["label"] if style["label"] not in right.get_legend_handles_labels()[1] else None)
    right.text(x, BUDGET + 300, f"forced: {int(g[forced].correct.sum())} correct, {int((~g[forced].correct).sum())} wrong",
               ha="center", fontsize=9)
right.axhline(BUDGET, color="black", ls="--", lw=1)
right.text(1.55, BUDGET, "budget", ha="right", va="bottom", fontsize=8)
right.set(xticks=range(len(GATES)), xticklabels=[f"{g.upper()}\nn = {(thinking.gate == g).sum()}" for g in GATES],
          xlim=(-.6, 1.6), ylim=(1800, BUDGET + 800), ylabel="Thinking tokens per answer", title="Thinking tokens")
right.legend(frameon=False, fontsize=8, loc="lower center", ncol=2)
fig.savefig(HERE / "figure.png", dpi=150)
print(f"Saved {HERE / 'figure.png'}")
