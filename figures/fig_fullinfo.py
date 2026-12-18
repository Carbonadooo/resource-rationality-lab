"""Figure: accuracy and reasoning effort with all 16 rows given (no buying).

Rebuild of the team's full-information figure. (a) Slope chart of exact-match accuracy for
direct answers (thinking off, 100 puzzles per circuit) vs thinking (two pilot runs, 10
puzzles per circuit each; one AND-OR response without a valid forced answer excluded), one
line per circuit labelled at its right end, 95% Wilson intervals, grey band = chance range
(1/6 to 1/4). (b) Thinking tokens per scored answer: hollow blue = correct, filled
vermilion = wrong; forced answers sit exactly at the 6,144-token budget (dashed).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter

from figures import style
from figures.data import ROOT

GATES = {"and": "A AND B", "and_or": "(A AND B)\nOR C"}
TICKS = ["A AND B", "(A AND B)\nOR C"]
CHANCE = {"and": 1 / 6, "and_or": 1 / 4}
BUDGET = 6144
RIGHT, WRONG = style.COLORS["Qwen3-4B"], style.COLORS["loss"]


def main():
    style.setup()
    direct = pd.read_csv(ROOT / "data/qwen3-4b/full/all16/results.csv")
    think = pd.concat([pd.read_csv(ROOT / f"data/qwen3-4b/pilot/{r}/results.csv")
                       for r in ("all16-think", "all16-think-v2")])
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.COLUMN, 2.0), gridspec_kw={"width_ratios": [1.3, 1],
                                                                                "wspace": 0.75})
    a.axhspan(1 / 6, 1 / 4, color="0.88", lw=0, zorder=0)
    a.text(0.5, 0.21, "chance", color="0.45", fontsize=6, va="center", ha="center")
    for gi, (gate, marker) in enumerate((("and", "o"), ("and_or", "s"))):
        dx = (gi - 0.5) * 0.1
        ps = []
        for k, d in enumerate((direct, think)):
            g = d[d.gate == gate]
            p, lo, hi = style.wilson(g.correct.astype(bool).sum(), len(g))
            ps.append(p)
            a.errorbar([k + dx], [p], yerr=[[p - lo], [hi - p]], fmt=marker, color=RIGHT, ms=4, mew=0.9,
                       elinewidth=0.8, capsize=1.5, zorder=3)
        a.plot([dx, 1 + dx], ps, color=RIGHT, lw=0.9, zorder=2)
        a.annotate(GATES[gate], (1 + dx, ps[1]), xytext=(7, -4 if gi else 3),
                   textcoords="offset points", fontsize=6, va="center", ha="left", color=RIGHT)
    a.set_xticks(range(2), ["Direct", "Thinking"])
    a.set_xlim(-0.3, 1.45)
    a.set_ylim(0, 1.05)
    a.set_yticks([0, .25, .5, .75, 1])
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set_ylabel("Correct")
    rng = np.random.default_rng(0)
    for gi, gate in enumerate(GATES):
        g = think[think.gate == gate]
        for _, r in g.iterrows():
            b.plot(gi + rng.uniform(-0.22, 0.22), min(r.thinking_tokens, BUDGET), "o",
                   color=RIGHT if r.correct else WRONG, ms=3.2, mew=0.6,
                   mfc="none" if r.correct else WRONG, alpha=0.9)
    b.axhline(BUDGET, color="black", ls="--", lw=0.7)
    b.text(1.55, BUDGET, "budget", fontsize=6, va="center", ha="left")
    b.text(1.55, BUDGET - 450, "wrong", fontsize=6, va="center", ha="left", color=WRONG)
    b.set_xticks(range(2), ["A AND\nB", "(A AND B)\nOR C"])
    b.set_xlim(-0.5, 1.5)
    b.set_ylim(1000, 6600)
    b.set_yticks([2000, 3000, 4000, 5000, 6000])
    b.set_ylabel("Thinking tokens")
    style.letter(a, "a", x=-0.28)
    style.letter(b, "b", x=-0.36)
    sns.despine(fig)
    print(style.save(fig, "fig_fullinfo"))


if __name__ == "__main__":
    main()
