"""Figure: when each policy stops, and how much it has solved by then (price 2).

Rebuild of the team's cumulative stopping figure in the shared style. For each
purchase count k: share of games stopped by k (left of each pair) and share solved
by k, as tie-averaged accuracy credit over all games (right of each pair). Qwen3-4B
pools its gain and loss games (200 per circuit); baselines run once per puzzle.
"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import PercentFormatter

from figures import style
from figures.data import outcomes

PRICE = 2
DEPTHS = np.arange(15)
SERIES = [  # policy, label, color, linestyle, marker
    ("Immediate MAP", "Guess after the free row", "0.6", ":", None),
    ("Early stop", "Early stop (no news twice)", "0.35", "--", None),
    ("Optimal", "Bayes-optimal", "black", "-", None),
    ("Qwen3-4B", "Qwen3-4B", style.COLORS["Qwen3-4B"], "-", "o"),
]
GATES = {"and": "A AND B", "and_or": "(A AND B) OR C"}


def profile(g):
    counts = g.groupby("purchases").credit.agg(["size", "sum"]).reindex(DEPTHS, fill_value=0)
    return counts["size"].cumsum() / len(g), counts["sum"].cumsum() / len(g)


def main():
    style.setup()
    o = outcomes()
    o = o[o.cost == PRICE]
    fig, axes = plt.subplots(1, 4, figsize=(style.FULL, 1.85), sharey=True, gridspec_kw={"wspace": 0.12})
    for gi, (gate, gname) in enumerate(GATES.items()):
        for policy, label, color, ls, mk in SERIES:
            stopped, solved = profile(o[(o.gate == gate) & (o.agent == policy)])
            for k, y in enumerate((stopped, solved)):
                axes[2 * gi + k].step(DEPTHS, y, where="post", color=color, ls=ls, lw=1.1,
                                      marker=mk, ms=2.2, label=label)
        axes[2 * gi].set_title(f"{gname}: stopped")
        axes[2 * gi + 1].set_title(f"{gname}: solved")
    for i, ax in enumerate(axes):
        ax.set_xticks([0, 4, 8, 12])
        ax.set_xlim(-0.3, 14.3)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Rows bought")
        style.letter(ax, "abcd"[i], x=-0.12 if i else -0.32)
    axes[0].set_ylabel("Share of games")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.99),
               ncol=4, handlelength=2.2, columnspacing=1.4)
    sns.despine(fig)
    print(style.save(fig, "fig_stopping"))


if __name__ == "__main__":
    main()
