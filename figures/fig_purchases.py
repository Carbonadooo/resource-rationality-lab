"""Figure: rows bought at each price, Qwen3-4B by wording against the Bayes-optimal policy.

Claim: the optimal policy buys less as rows get more expensive and stops buying at
price 10; Qwen3-4B buys more under either wording. Price 0 has neutral wording only,
so both wording lines start from the same point. Error bars: 95% bootstrap over puzzles.
"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D

from figures import style
from figures.data import outcomes

PRICES = [0, 2, 10]
GATES = {"and": "A AND B", "and_or": "(A AND B) OR C"}


def stat(d):
    return style.boot_mean(d, "purchases")


def draw(ax, xs, stats, color, marker, ls="-"):
    m = np.array([s[0] for s in stats])
    err = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])
    ax.errorbar(xs, m, yerr=err, color=color, ls=ls, marker=marker, ms=3.5, lw=1.0, elinewidth=0.7,
                capsize=1.5, mec=color, mew=0.8)


def main():
    style.setup()
    o = outcomes()
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN, 2.0), sharey=True)
    for ax, (gate, title) in zip(axes, GATES.items()):
        opt = o[(o.gate == gate) & (o.agent == "Optimal")]
        draw(ax, PRICES, [stat(opt[opt.cost == c]) for c in PRICES], "black", "s")
        q = o[(o.gate == gate) & (o.agent == "Qwen3-4B")]
        neutral = stat(q[q.cost == 0])
        for w, mk in (("gain", "o"), ("loss", "^")):
            draw(ax, PRICES, [neutral] + [stat(q[(q.cost == c) & (q.framing == w)]) for c in (2, 10)],
                 style.COLORS[w], mk)
        draw(ax, [0], [neutral], style.COLORS["Qwen3-4B"], "o")  # shared neutral start
        ax.set_title(title)
        ax.set_xticks(PRICES)
        ax.set_xlim(-1, 11)
        ax.set_xlabel("Price per row (points)")
        style.letter(ax, "ab"[gate == "and_or"], x=-0.3 if gate == "and" else -0.12)
    axes[0].set_ylabel("Rows bought (mean)")
    axes[0].set_ylim(-0.3, 8)
    handles = [Line2D([], [], color="black", marker="s", ms=3.5, label="Bayes-optimal"),
               Line2D([], [], color=style.COLORS["Qwen3-4B"], marker="o", ms=3.5, ls="none",
                      label="Qwen3-4B, neutral"),
               Line2D([], [], color=style.COLORS["gain"], marker="o", ms=3.5, label="Qwen3-4B, gain"),
               Line2D([], [], color=style.COLORS["loss"], marker="^", ms=3.5, label="Qwen3-4B, loss")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.99), ncol=2,
               handlelength=1.8, columnspacing=1.2)
    sns.despine(fig)
    print(style.save(fig, "fig_purchases"))


if __name__ == "__main__":
    main()
