"""Figure: accuracy and reasoning effort with all 16 rows given (no buying).

Rebuild of the team's full-information figure. (a) Exact-match accuracy by circuit for
direct answers (thinking off, 100 puzzles per circuit) and thinking (two pilot runs, 10
puzzles per circuit each; one AND-OR response without a valid forced answer excluded),
with 95% Wilson intervals and each circuit's chance level. (b) Thinking tokens per scored
answer: circles finished reasoning, triangles hit the 6,144-token budget and were forced
to answer; colour marks correct vs wrong.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from figures import style
from figures.data import ROOT

GATES = {"and": "A AND B", "and_or": "(A AND B)\nOR C"}
TICKS = ["A AND\nB", "(A AND B)\nOR C"]
CHANCE = {"and": 1 / 6, "and_or": 1 / 4}
BUDGET = 6144
RIGHT, WRONG = style.COLORS["Qwen3-4B"], style.COLORS["loss"]


def main():
    style.setup()
    direct = pd.read_csv(ROOT / "data/qwen3-4b/full/all16/results.csv")
    think = pd.concat([pd.read_csv(ROOT / f"data/qwen3-4b/pilot/{r}/results.csv")
                       for r in ("all16-think", "all16-think-v2")])
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.COLUMN, 2.0), gridspec_kw={"width_ratios": [1, 1.25],
                                                                                "wspace": 0.55})
    for gi, gate in enumerate(GATES):
        a.plot([gi - 0.32, gi + 0.32], [CHANCE[gate]] * 2, color=style.REF, lw=1.0, ls=":")
        for k, (d, filled) in enumerate(((direct, False), (think, True))):
            g = d[d.gate == gate]
            p, lo, hi = style.wilson(g.correct.astype(bool).sum(), len(g))
            x = gi + (k - 0.5) * 0.36
            a.errorbar([x], [p], yerr=[[p - lo], [hi - p]], fmt="o", color=RIGHT, mfc=RIGHT if filled else "white",
                       mec=RIGHT, ms=4, mew=0.9, elinewidth=0.8, capsize=1.5)
            a.annotate(f"{p:.0%}", (x, hi), xytext=(0, 2), textcoords="offset points", ha="center",
                       va="bottom", fontsize=6)
    a.set_xticks(range(2), TICKS)
    a.set_xlim(-0.6, 1.6)
    a.set_ylim(0, 1.12)
    a.set_yticks([0, .25, .5, .75, 1])
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set_ylabel("Correct")
    a.legend(handles=[Line2D([], [], marker="o", color=RIGHT, mfc="white", ls="none", ms=4, label="direct"),
                      Line2D([], [], marker="o", color=RIGHT, ls="none", ms=4, label="thinking"),
                      Line2D([], [], color=style.REF, ls=":", label="chance")],
             loc="center left", bbox_to_anchor=(0.0, 0.52), handlelength=1.2, borderaxespad=0)
    rng = np.random.default_rng(0)
    for gi, gate in enumerate(GATES):
        g = think[think.gate == gate]
        for _, r in g.iterrows():
            b.plot(gi + rng.uniform(-0.22, 0.22), min(r.thinking_tokens, BUDGET),
                   "^" if r.forced_answers else "o", color=RIGHT if r.correct else WRONG,
                   ms=3.2, mew=0.6, mfc="none" if r.correct else WRONG, alpha=0.9)
    b.axhline(BUDGET, color="black", ls="--", lw=0.7)
    b.set_xticks(range(2), TICKS)
    b.set_xlim(-0.6, 1.6)
    b.set_ylim(1000, 6600)
    b.set_yticks([2000, 3000, 4000, 5000, 6000])
    b.set_ylabel("Thinking tokens (dashed: budget)")
    b.legend(handles=[Line2D([], [], marker="o", color=RIGHT, mfc="none", ls="none", ms=3.5, label="finished, correct"),
                      Line2D([], [], marker="^", color=RIGHT, mfc="none", ls="none", ms=3.5, label="forced, correct"),
                      Line2D([], [], marker="^", color=WRONG, ls="none", ms=3.5, label="forced, wrong")],
             loc="lower left", bbox_to_anchor=(0.0, 0.0), handlelength=1, borderaxespad=0.1, fontsize=6)
    style.letter(a, "a", x=-0.55)
    style.letter(b, "b", x=-0.5)
    sns.despine(fig)
    print(style.save(fig, "fig_fullinfo"))


if __name__ == "__main__":
    main()
