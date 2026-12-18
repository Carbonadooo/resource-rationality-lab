"""Figure: gain vs loss wording at identical prices and payoffs (dumbbells).

Each row joins mean rows bought under gain wording (light) and loss wording
(dark). Segment length is the framing effect. The black tick is the optimal
policy's purchases, which cannot depend on wording because payoffs are equal.
Top block: matched bank (JSON actions, 14-purchase cap). Bottom block:
Boyuan's letter-choice protocol on the earlier bank (8-purchase cap).
"""
import json
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures import style
from figures.data import ROOT, _baselines, outcomes

LIGHT = "#a9cbf2"  # tint of the Qwen3-4B blue for gain wording
GATES = {"and": "AND", "and_or": "AND–OR"}


def letter_games() -> pd.DataFrame:
    games = [json.loads(l) for l in (ROOT / "results/qwen3-4b/full.jsonl").read_text().splitlines()]
    return pd.DataFrame([{"experiment_id": g["task"]["experiment_id"], "gate": g["task"]["gate"],
                          "cost": g["task"]["cost"], "framing": g["task"]["framing"],
                          "purchases": g["purchases"]} for g in games])


def letter_optimal() -> pd.DataFrame:
    """Optimal purchases on Boyuan's regenerated bank (cap 8), same planner as the baselines."""
    base = _baselines()
    bank = ROOT / "data/activations/boyuan-bank/generated/full"
    man = json.loads((bank / "manifest.json").read_text())["trials"]
    key = {(k["experiment_id"], k["gate"]): k for k in json.loads((bank / "answer_key.json").read_text())["trials"]}
    cfg = SimpleNamespace(reward_correct=20, reward_wrong=0, initial_observations=1, max_purchases=8)
    planners = {g: base.Planner(g, cfg, costs=(2, 10)) for g in GATES}
    rows = []
    for t in man:
        path = list(planners[t["gate"]].trajectory(t, key[t["experiment_id"], t["gate"]]))
        for i, cost in enumerate((2, 10)):
            stop = next(s[i] for s in path if s[i]["capped"] or s[i]["eu_stop"] + 1e-10 >= s[i]["eu_continue"])
            rows.append({"experiment_id": t["experiment_id"], "gate": t["gate"], "cost": cost,
                         "purchases": stop["purchases"]})
    return pd.DataFrame(rows)


def main():
    style.setup()
    o = outcomes()
    matched = o[(o.agent == "Qwen3-4B") & (o.cost > 0)]
    matched_opt = o[(o.agent == "Optimal") & (o.cost > 0)]
    letters, letters_opt = letter_games(), letter_optimal()
    blocks = [("Matched bank · JSON actions", matched, matched_opt),
              ("Earlier bank · letter choice", letters[letters.cost > 0], letters_opt)]
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN, 2.0), sharey=True)
    for ax, (gate, title) in zip(axes, GATES.items()):
        y, ticks, labels = 0, [], []
        for bi, (block, df, opt) in enumerate(blocks):
            for cost in (2, 10):
                d = df[(df.gate == gate) & (df.cost == cost)]
                g = style.boot_mean(d[d.framing == "gain"], "purchases")
                l = style.boot_mean(d[d.framing == "loss"], "purchases")
                best = opt[(opt.gate == gate) & (opt.cost == cost)]["purchases"].mean()
                ax.plot([g[0], l[0]], [y, y], color="#c9c9c9", lw=2.2, solid_capstyle="round", zorder=1)
                for (m, lo, hi), c in ((g, LIGHT), (l, style.COLORS["Qwen3-4B"])):
                    ax.plot([lo, hi], [y, y], color=c, lw=0.8, zorder=2)
                    ax.plot([m], [y], "o", color=c, markeredgecolor="white", markeredgewidth=0.6, ms=5.5, zorder=3)
                ax.plot([best, best], [y - .3, y + .3], color=style.INK, lw=1.3, zorder=4)
                if gate == "and_or" and bi == 1 and cost == 10:  # one-time key next to the biggest effect
                    ax.annotate("gain", (g[0], y), xytext=(0, -7), textcoords="offset points", ha="center",
                                fontsize=6.5, color=style.INK2)
                    ax.annotate("loss", (l[0], y), xytext=(0, -7), textcoords="offset points", ha="center",
                                fontsize=6.5, color=style.INK2)
                    ax.annotate("optimal", (best, y), xytext=(2, 7), textcoords="offset points", ha="left",
                                fontsize=6.5, color=style.INK2)
                ticks.append(y)
                labels.append(f"price {cost}")
                y += 1
            if gate == "and":
                ax.text(-0.04, y - 2.55, block, transform=ax.get_yaxis_transform(), ha="right",
                        va="center", fontsize=7, fontweight="bold", color=style.INK)
            y += 0.6
        ax.set_yticks(ticks, labels)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left", color=style.INK)
        ax.set_xlim(-0.3, 8)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Rows bought (mean)")
    axes[0].invert_yaxis()
    print(style.save(fig, "fig_framing"))


if __name__ == "__main__":
    main()
