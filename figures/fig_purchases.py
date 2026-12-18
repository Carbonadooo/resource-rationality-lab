"""Figure: evidence bought at each price, models against the Bayesian optimal policy.

Claim: the optimal policy buys less as rows get more expensive (and stops buying
at price 10); Qwen3-4B buys *more*. Gain and loss wordings are pooled here
(their difference is the framing figure).
"""
import matplotlib.pyplot as plt

from figures import style
from figures.data import outcomes

PRICES = [0, 2, 10]
LABELS = {"Optimal": (0, 6, 4, "left"), "Qwen3-4B": (2, 0, 8, "center"),
          "Qwen3.5-9B": (2, 0, 9, "center")}
GATES = {"and": "AND (2 of 4 switches)", "and_or": "AND–OR (3 of 4 switches)"}
SERIES = [  # (agent, label, kwargs)
    ("Optimal", "Optimal", dict(**style.marker(style.COLORS["Optimal"], True, marker="s"))),
    ("Qwen3-4B", "Qwen3-4B", dict(**style.marker(style.COLORS["Qwen3-4B"], False))),
    ("Qwen3.5-9B", "Qwen3.5-9B", dict(**style.marker(style.COLORS["Qwen3.5-9B"], False, marker="D"))),
]


def main():
    style.setup()
    o = outcomes()
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN, 1.75), sharey=True)
    for ax, (gate, title) in zip(axes, GATES.items()):
        for i, (agent, label, kw) in enumerate(SERIES):
            d = o[(o.agent == agent) & (o.gate == gate)]
            stats = [style.boot_mean(d[d.cost == c], "purchases") for c in PRICES]
            x = [p + (i - 1) * 0.09 for p in range(len(PRICES))]
            mean = [s[0] for s in stats]
            ax.errorbar(x, mean, yerr=[[m - s[1] for m, s in zip(mean, stats)],
                                       [s[2] - m for m, s in zip(mean, stats)]],
                        capsize=0, elinewidth=0.8, **kw)
            if gate == "and_or":  # direct labels instead of a legend, placed clear of each other
                k, dx, dy, ha = LABELS[agent]
                ax.annotate(label, (x[k], mean[k]), xytext=(dx, dy), textcoords="offset points",
                            va="center", ha=ha, fontsize=7, color=style.INK)
        ax.set_title(title, loc="left", color=style.INK)
        ax.set_xticks(range(len(PRICES)), [f"{p}" for p in PRICES])
        ax.set_xlim(-0.35, 2.35)
        ax.set_xlabel("Price per row (points)")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Rows bought (mean)")
    axes[0].set_ylim(-0.35, 8)
    print(style.save(fig, "fig_purchases"))


if __name__ == "__main__":
    main()
