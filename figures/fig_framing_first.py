"""Figure: framing effect on the first buy decision, as a paired scatter.

Each point is one puzzle at one price. x = P(buy) under gain wording, y = P(buy) under
payoff-equivalent loss wording; points above the dashed y = x diagonal buy more under
loss. Two panels, one per circuit; price 2 is a hollow marker, price 10 a filled one.

Data: data/framing/first_decision.csv, one row per puzzle x price x wording with
columns experiment_id, gate (and|and_or), cost (2|10), wording
(neutral|gain|loss|gain_total|loss_total) and p_buy, already averaged over the three
paraphrases and two option orders. Only gain and loss are plotted. Until that file is
pushed, the figure uses a STAND-IN: the first decision of the letter-choice games in
results/qwen3-4b/full.jsonl (no paraphrases), and labels itself "Stand-in data".
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from figures import style
from figures.data import ROOT

DATA = ROOT / "data/framing/first_decision.csv"
GATES = {"and": "A AND B", "and_or": "(A AND B) OR C"}


def load():
    if DATA.exists():
        return pd.read_csv(DATA), False
    rows = []
    for line in (ROOT / "results/qwen3-4b/full.jsonl").read_text().splitlines():
        g = json.loads(line)
        t, d = g["task"], g["decisions"][0]
        buy = [k for k, v in d["options"].items() if v["action"] == "buy"][0]
        rows.append({"experiment_id": t["experiment_id"], "gate": t["gate"], "cost": t["cost"],
                     "wording": t["framing"], "p_buy": d["action_probabilities"].get(buy, 0.0)})
    return pd.DataFrame(rows), True


def main():
    style.setup()
    df, standin = load()
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN, 1.75), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.12})
    stats = []
    for i, (ax, (gate, title)) in enumerate(zip(axes, GATES.items())):
        ax.plot([0, 1], [0, 1], ls="--", lw=0.5, color="0.6", zorder=1)
        for cost, filled in ((2, False), (10, True)):
            d = df[(df.gate == gate) & (df.cost == cost)]
            w = d.pivot_table(index="experiment_id", columns="wording", values="p_buy")[["gain", "loss"]].dropna()
            ax.plot(w.gain, w.loss, "o", ms=2.8, mew=0.5, color="0.1", alpha=0.6,
                    mfc="0.1" if filled else "none", zorder=2)
            stats.append((title, cost, float((w.loss > w.gain).mean()), len(w)))
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_title(title)
        ax.set_xlabel("P(buy), gain wording")
        style.letter(ax, "ab"[i], x=-0.3 if i == 0 else -0.12)
    axes[0].set_ylabel("P(buy), loss wording")
    axes[0].text(0.03, 0.97, "more buying under loss", transform=axes[0].transAxes, fontsize=6,
                 color="0.5", va="top", ha="left")
    axes[1].legend(handles=[Line2D([], [], marker="o", ls="none", ms=2.8, mew=0.5, color="0.1", mfc="none",
                                   label="price 2"),
                            Line2D([], [], marker="o", ls="none", ms=2.8, mew=0.5, color="0.1", label="price 10")],
                   loc="lower right", handletextpad=0.1, borderaxespad=0.2, labelspacing=0.3)
    sns.despine(fig)
    if standin:
        fig.text(1.0, 0.99, "Stand-in data", ha="right", va="bottom", fontsize=6, color="0.5")
    for t, c, f, n in stats:
        print(f"{t} price {c}: {f:.2f} above diagonal (n={n})")
    print(style.save(fig, "fig_framing_first"))


if __name__ == "__main__":
    main()
