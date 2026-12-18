"""Figure: gain vs loss wording at identical prices and payoffs, Qwen3-4B.

Point plot of mean rows bought by price, one color per wording; the black dashed
segment is the optimal policy, which cannot depend on wording because payoffs
are equal. Top row: matched bank (JSON actions, 14-purchase cap). Bottom row:
Boyuan's letter-choice protocol on the earlier bank (8-purchase cap).
Error bars: 95% bootstrap over puzzles.
"""
import json
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from figures import style
from figures.data import ROOT, _baselines, outcomes

LIGHT = "#a9cbf2"  # tint of the Qwen3-4B blue for gain wording
GATES = {"and": "Circuit: A AND B", "and_or": "Circuit: (A AND B) OR C"}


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
    from matplotlib.lines import Line2D
    style.setup()
    o = outcomes()
    matched = o[(o.agent == "Qwen3-4B") & (o.cost > 0)]
    matched_opt = o[(o.agent == "Optimal") & (o.cost > 0)]
    letters, letters_opt = letter_games(), letter_optimal()
    blocks = [("JSON actions", matched, matched_opt),
              ("Letter choice", letters[letters.cost > 0], letters_opt)]
    fig, axes = plt.subplots(2, 2, figsize=(style.COLUMN, 2.9), sharex=True, sharey=True)
    for r, (block, df, opt) in enumerate(blocks):
        for c, (gate, title) in enumerate(GATES.items()):
            ax = axes[r, c]
            for k, (w, mk) in enumerate((("gain", "o"), ("loss", "s"))):
                style.points(ax, df[(df.gate == gate) & (df.framing == w)], "cost", [2, 10],
                             offset=0, color=style.COLORS[w], marker=mk, numeric=True)
            ax.set_xlim(0, 12)
            style.letter(ax, "abcd"[2 * r + c], x=-0.3)
            for i, cost in enumerate((2, 10)):
                best = opt[(opt.gate == gate) & (opt.cost == cost)]["purchases"].mean()
                ax.plot([cost - 1, cost + 1], [best, best], color="black", ls="--", lw=0.8)
            if r == 0:
                ax.set_title(title)
            ax.set_xlabel("Price per row (points)" if r == 1 else "")
            ax.set_ylabel(f"{block}\nRows bought (mean)" if c == 0 else "")
    handles = [Line2D([], [], color=style.COLORS["gain"], marker="o", label="gain wording"),
               Line2D([], [], color=style.COLORS["loss"], marker="s", label="loss wording"),
               Line2D([], [], color="black", ls="--", label="optimal")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=3,
               handlelength=1.6, columnspacing=1.0)
    axes[0, 0].set_ylim(-0.3, 8)
    sns.despine(fig)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    print(style.save(fig, "fig_framing"))


if __name__ == "__main__":
    main()
