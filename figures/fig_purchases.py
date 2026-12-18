"""Figure: evidence bought at each price, models against the Bayesian optimal policy.

Claim: the optimal policy buys less as rows get more expensive (and stops buying
at price 10); Qwen3-4B buys *more*. Gain and loss wordings are pooled here
(their difference is the framing figure). Error bars: 95% bootstrap over puzzles.
"""
import matplotlib.pyplot as plt
import seaborn as sns

from figures import style
from figures.data import outcomes

AGENTS = ["Optimal", "Qwen3-4B", "Qwen3.5-9B"]
MARKERS = ["s", "o", "D"]
GATES = {"and": "AND (2 relevant)", "and_or": "AND–OR (3 relevant)"}


def main():
    style.setup()
    o = outcomes()
    o = o[o.agent.isin(AGENTS)]
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN, 1.9), sharey=True)
    for ax, (gate, title) in zip(axes, GATES.items()):
        for i, (agent, mk) in enumerate(zip(AGENTS, MARKERS)):
            style.points(ax, o[(o.gate == gate) & (o.agent == agent)], "cost", [0, 2, 10],
                         offset=(i - 1) * 0.3, label=agent, color=style.COLORS[agent], marker=mk, numeric=True)
        ax.set_xlim(-1, 11)
        style.letter(ax, "ab"[gate == "and_or"])
        ax.set_title(title)
        ax.set_xlabel("Price per row (points)")
    axes[0].set_ylabel("Rows bought (mean)")
    axes[1].set_ylabel("")
    axes[0].legend(title=None, loc="upper left", handlelength=1.2)
    sns.despine(fig)
    print(style.save(fig, "fig_purchases"))


if __name__ == "__main__":
    main()
