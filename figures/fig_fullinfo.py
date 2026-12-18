"""Figure: accuracy with all 16 rows given (no buying), answering directly vs after thinking.

Slope chart, one line per circuit labelled at its right end, 95% Wilson intervals; grey
band = chance range (1/6 to 1/4). Direct: thinking off, 100 puzzles per circuit. Thinking:
two pilot runs, 20 and 19 scored answers (one AND-OR response without a valid forced answer
excluded). Token counts (all 3 wrong answers hit the 6,144-token budget) go in the caption.
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter

from figures import style
from figures.data import ROOT

GATES = {"and": "A AND B", "and_or": "(A AND B)\nOR C"}
CHANCE = {"and": 1 / 6, "and_or": 1 / 4}
RIGHT = style.COLORS["Qwen3-4B"]


def main():
    style.setup()
    direct = pd.read_csv(ROOT / "data/qwen3-4b/full/all16/results.csv")
    think = pd.concat([pd.read_csv(ROOT / f"data/qwen3-4b/pilot/{r}/results.csv")
                       for r in ("all16-think", "all16-think-v2")])
    fig, a = plt.subplots(figsize=(2.3, 1.9))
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
    sns.despine(fig)
    print(style.save(fig, "fig_fullinfo"))


if __name__ == "__main__":
    main()
