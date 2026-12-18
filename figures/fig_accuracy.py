"""Figure: accuracy against chance. Without thinking, models ignore the evidence.

Each row is one condition, gates pooled. The gray tick on each row is that
row's own chance level (1/6 for AND, 1/4 for AND-OR, 1/C(n,2) for Hu et al.'s
items with n variables). Hollow = direct answer, filled = thinking. Intervals
are 95% Wilson intervals on the pooled proportion.
"""
import json
from math import comb

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from figures import style
from figures.data import ROOT

CHANCE = {"and": 1 / 6, "and_or": 1 / 4}


def ours(*paths, **filters):
    d = pd.concat([pd.read_csv(ROOT / p) for p in paths])
    for k, v in filters.items():
        d = d[d[k] == v]
    return d["correct"].astype(bool).sum(), len(d), d["gate"].map(CHANCE).mean()


def letters():
    games = [json.loads(l) for l in (ROOT / "results/qwen3-4b/full.jsonl").read_text().splitlines()]
    k = sum(g["correct"] for g in games)
    return k, len(games), sum(CHANCE[g["task"]["gate"]] for g in games) / len(games)


def hu(condition):
    z = pd.read_csv(ROOT / "data/external/zhimin-its/trajectories.csv")
    z = z[z.condition == condition]
    return z.is_correct.sum(), len(z), (1 / z.num_vars.map(lambda n: comb(n, 2))).mean()


def rows():
    b, e, q4, q9 = style.COLORS["Optimal"], style.COLORS["external"], style.COLORS["Qwen3-4B"], style.COLORS["Qwen3.5-9B"]
    return [
        ("Our task (4 switches, rows revealed one at a time)", None),
        ("Bayesian observer, all 16 rows", ((200, 200, 0.208), b, True, "s")),
        ("Qwen3-4B, all 16 rows free · thinking*", (ours("data/qwen3-4b/pilot/all16-think/results.csv",
                                                       "data/qwen3-4b/pilot/all16-think-v2/results.csv"), q4, True, "o")),
        ("Qwen3-4B, all 16 rows free", (ours("data/qwen3-4b/full/all16/results.csv"), q4, False, "o")),
        ("Qwen3-4B, all 16 rows free · sentences", (ours("data/qwen3-4b/full/all16-sentences/results.csv"), q4, False, "o")),
        ("Qwen3-4B, buying rows", (ours("data/qwen3-4b/full/direct/results.csv"), q4, False, "o")),
        ("Qwen3-4B, buying rows · sentences", (ours("data/qwen3-4b/full/direct-sentences/results.csv"), q4, False, "o")),
        ("Qwen3-4B, buying rows · letter choice†", (letters(), q4, False, "^")),
        ("Qwen3.5-9B, buying rows", (ours("results/qwen35-9b/full100/results.csv"), q9, False, "D")),
        ("Hu et al. (2026): all evidence shown, 3–16 variables", None),
        ("DeepSeek-R1 · thinking", (hu("deepseek-r1"), e, True, "o")),
        ("Qwen3-Next-80B · thinking", (hu("qwen3-thinking"), e, True, "o")),
        ("DeepSeek-V3 · instruct", (hu("deepseek-v3"), e, False, "s")),
        ("Qwen3-Next-80B · instruct", (hu("qwen3-instruct"), e, False, "s")),
        ("DeepSeek-V3 · forced direct", (hu("deepseek-v3-force"), e, False, "o")),
        ("Qwen3-Next-80B · forced direct", (hu("qwen3-instruct-force"), e, False, "o")),
    ]


def main():
    from matplotlib.lines import Line2D
    style.setup()
    items = rows()
    fig, ax = plt.subplots(figsize=(4.7, 2.9))  # full-width (figure*): labels add ~2.1 in
    y = 0
    ticks, labels, heads = [], [], []
    for label, spec in items:
        if spec is None:  # section header row
            y += 0.4 if y else 0
            heads.append((y, label))
            y += 1
            continue
        (k, n, chance), color, filled, mk = spec
        p, lo, hi = style.wilson(k, n)
        ax.plot([chance], [y], marker="|", color=style.REF, ms=7, mew=1.2, linestyle="none")
        ax.errorbar([p], [y], xerr=[[p - lo], [hi - p]], fmt=mk, color=color, ecolor=color, elinewidth=0.8,
                    capsize=2, mfc=color if filled else "white", mec=color, mew=0.9, ms=4)
        ax.annotate(f"{p:.0%} ({n})", (1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=6.5)
        ticks.append(y)
        labels.append(label)
        y += 1
    ax.set_yticks(ticks, labels)
    for hy, text in heads:
        ax.text(-0.02, hy, text, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.03)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Correct answers (%)")
    handles = [Line2D([], [], marker="o", color="0.3", mfc="white", ls="none", label="direct answer"),
               Line2D([], [], marker="o", color="0.3", ls="none", label="thinking"),
               Line2D([], [], marker="|", color=style.REF, ms=7, mew=1.2, ls="none", label="chance")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, handletextpad=0.3,
              columnspacing=1.0, borderaxespad=0.2)
    sns.despine(ax=ax)
    print(style.save(fig, "fig_accuracy"))


if __name__ == "__main__":
    main()
