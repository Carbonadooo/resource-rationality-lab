"""Figure: P(buy) at the first decision under payoff-equivalent wordings.

Final design for the team's framing figure (Methods > Action Probability Estimation):
one panel per circuit x price, wordings on x, one thin grey line per puzzle joining
its matched conditions, coloured means with 95% bootstrap intervals over puzzles.

Data: data/framing/first_decision.csv, one row per puzzle x price x wording with
columns experiment_id, gate (and|and_or), cost (2|10), wording
(neutral|gain|loss|gain_total|loss_total) and p_buy, already averaged over the three
paraphrases and two option orders. Until that file is pushed, the figure uses a
STAND-IN: the first decision of the letter-choice games in results/qwen3-4b/full.jsonl
(no paraphrases, no "+ total" wordings, neutral only at price 0), and says so on the plot.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from figures import style
from figures.data import ROOT

DATA = ROOT / "data/framing/first_decision.csv"
ORDER = ["neutral", "gain", "loss", "gain_total", "loss_total"]
LABELS = {"neutral": "Neutral", "gain": "Gain", "loss": "Loss", "gain_total": "Gain\n+ total",
          "loss_total": "Loss\n+ total"}
PAIRS = [("gain", "loss"), ("gain_total", "loss_total")]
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
    df = pd.DataFrame(rows)
    neutral = df[df.cost == 0]  # stand-in has neutral wording only at price 0: show it in both
    df = pd.concat([df[df.cost > 0]] + [neutral.assign(cost=c) for c in (2, 10)])
    return df, True


def main():
    style.setup()
    df, standin = load()
    present = [w for w in ORDER if w in set(df.wording)]
    color = {"neutral": style.COLORS["Qwen3-4B"], "gain": style.COLORS["gain"], "loss": style.COLORS["loss"],
             "gain_total": style.COLORS["gain"], "loss_total": style.COLORS["loss"]}
    fig, axes = plt.subplots(1, 4, figsize=(style.FULL, 1.95), sharey=True, gridspec_kw={"wspace": 0.1})
    panels = [(g, c) for g in GATES for c in (2, 10)]
    for i, (ax, (gate, cost)) in enumerate(zip(axes, panels)):
        d = df[(df.gate == gate) & (df.cost == cost)]
        wide = d.pivot_table(index="experiment_id", columns="wording", values="p_buy")
        x = {w: k for k, w in enumerate(present)}
        for a, b in PAIRS:
            if a in wide and b in wide:
                for _, r in wide[[a, b]].dropna().iterrows():
                    ax.plot([x[a], x[b]], [r[a], r[b]], color="0.75", lw=0.3, alpha=0.6, zorder=1)
        for w in present:
            m, lo, hi = style.boot_mean(d[d.wording == w], "p_buy")
            ax.errorbar([x[w]], [m], yerr=[[m - lo], [hi - m]], fmt="o", color=color[w], ms=4,
                        mfc="white" if w.endswith("total") else color[w], mew=0.9, elinewidth=0.8,
                        capsize=1.5, zorder=3)
        ax.set_xticks(range(len(present)), [LABELS[w] for w in present])
        ax.set_xlim(-0.5, len(present) - 0.5)
        ax.set_title(f"{GATES[gate]} · price {cost}")
        style.letter(ax, "abcd"[i], x=-0.3 if i == 0 else -0.08)
    axes[0].set_ylabel("P(buy) at first decision")
    axes[0].set_ylim(0, 1)
    sns.despine(fig)
    if standin:
        fig.text(0.5, 1.02, "STAND-IN DATA (earlier letter-choice games). Replace with "
                 "data/framing/first_decision.csv", ha="center", fontsize=7, color=style.COLORS["loss"])
    print(style.save(fig, "fig_framing_first"))


if __name__ == "__main__":
    main()
