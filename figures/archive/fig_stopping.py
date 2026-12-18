"""Figure: Qwen3-4B buys as many rows as other policies but is no more accurate than guessing now (price 2).

Error bars: 95% bootstrap over experiments. n: Qwen3-4B 200 games per circuit (gain and loss
pooled); each baseline 100 puzzles per circuit.
"""
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter

from figures import style
from figures.data import outcomes

PRICE = 2
GATES = {"and": "A AND B", "and_or": "(A AND B) OR C"}
POLICIES = [  # agent, label, color
    ("Immediate MAP", "Guess now", style.REF),
    ("Early stop", "Early stop", style.REF),
    ("Optimal", "Optimal", "black"),
    ("Qwen3-4B", "Qwen3-4B", style.COLORS["Qwen3-4B"]),
]
# label offset in points (dx, dy) and alignment, per gate and policy
PLACE = {
    "and": {"Immediate MAP": ((8, 0), "left", "center"), "Early stop": ((0, 11), "center", "bottom"),
            "Optimal": ((-8, 0), "right", "center"), "Qwen3-4B": ((8, 0), "left", "center")},
    "and_or": {"Immediate MAP": ((3, -11), "left", "top"), "Early stop": ((0, 12), "center", "bottom"),
               "Optimal": ((0, -14), "center", "top"), "Qwen3-4B": ((-8, 0), "right", "center")},
}


def main():
    style.setup()
    o = outcomes()
    o = o[o.cost == PRICE]
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN, 1.9), sharey=True)
    for i, (ax, (gate, title)) in enumerate(zip(axes, GATES.items())):
        for agent, label, color in POLICIES:
            d = o[(o.gate == gate) & (o.agent == agent)]
            x, xlo, xhi = style.boot_mean(d, "purchases")
            y, ylo, yhi = style.boot_mean(d, "credit")
            print(f"{gate:7s} {agent:14s} rows {x:.2f} [{xlo:.2f},{xhi:.2f}]  correct {y:.3f} [{ylo:.3f},{yhi:.3f}]")
            ax.errorbar(x, y, xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]], fmt="o", color=color,
                        ms=3.5, lw=0.8, elinewidth=0.7, capsize=1.5, mec=color)
            (dx, dy), ha, va = PLACE[gate][agent]
            ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=6, color=color)
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Rows bought (mean)")
        style.letter(ax, "ab"[i], x=-0.3 if i == 0 else -0.12)
    axes[0].set_ylabel("Correct")
    sns.despine(fig)
    print(style.save(fig, "fig_stopping"))


if __name__ == "__main__":
    main()
