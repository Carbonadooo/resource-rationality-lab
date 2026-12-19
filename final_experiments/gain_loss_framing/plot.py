"""Plot the first-decision probability of buying by payoff wording (figure.png).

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
CELLS = ["neutral", "gain_plain", "loss_plain", "gain_total", "loss_total"]
NAMES = {"neutral": "Neutral", "gain_plain": "Gain", "loss_plain": "Loss",
         "gain_total": "Gain\n+ total", "loss_total": "Loss\n+ total"}
PAIRS = (("gain_plain", "loss_plain"), ("gain_total", "loss_total"))

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110,
                     "font.size": 10, "axes.titlelocation": "left"})

raw = pd.read_csv(HERE.parents[1] / "data/qwen3-4b/full/framing-probe/results.csv")
raw = raw[raw.cell.isin(CELLS)]
# One value per item, gate, price and wording: the mean over paraphrases and letter orders.
items = raw.groupby(["experiment_id", "gate", "price", "cell"], as_index=False).p_buy.mean()
prices = sorted(items.price.unique())
columns = [(price, cell) for price in prices for cell in CELLS]
x = {key: i + (i // len(CELLS)) * .8 for i, key in enumerate(columns)}
low, high = items.p_buy.min(), items.p_buy.max()

fig, axes = plt.subplots(2, 1, figsize=(15, 9.5), sharey=True, layout="constrained")
for ax, gate in zip(axes, ("and", "and_or")):
    g = items[items.gate == gate]
    value = {key: g[(g.price == key[0]) & (g.cell == key[1])].set_index("experiment_id").p_buy for key in columns}
    for price in prices:
        for gain, loss in PAIRS:
            a, b = value[price, gain], value[price, loss]
            for item in a.index:
                ax.plot([x[price, gain], x[price, loss]], [a[item], b[item]], color="black", lw=.4, alpha=.25)
    labels = []
    for key in columns:
        v = value[key]
        neutral = key[1] == "neutral"
        spread = (pd.Series(range(len(v))) % 9 - 4).values * .02 * neutral
        ax.scatter(x[key] + spread, v, s=8, color="0.5" if neutral else "black")
        labels.append(f"{NAMES[key[1]]}\n{v.mean():.2f} ± {v.std():.2f}")
    ax.set(xticks=[x[k] for k in columns], xticklabels=labels, ylim=(low - .02, high + .03),
           title=gate.upper(), ylabel="P(buy) at first decision")
    for price in prices:
        middle = (x[price, CELLS[0]] + x[price, CELLS[-1]]) / 2
        ax.text(middle, 1.0, f"price {price}", ha="center", va="bottom", fontsize=10,
                transform=ax.get_xaxis_transform())
    ax.grid(axis="y", alpha=.2)
axes[0].text(.995, .97, f"n = {items.experiment_id.nunique()} items per condition\nlabels: mean ± SD",
             transform=axes[0].transAxes, fontsize=9, ha="right", va="top")
fig.savefig(HERE / "figure.png", dpi=150)
print(f"Saved {HERE / 'figure.png'}")
