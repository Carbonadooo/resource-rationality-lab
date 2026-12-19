"""Bayesian evidence quantities and purchase log odds. Probes on Qwen3-4B activations (letter-choice runs, thinking off).

(a-d) Out-of-sample R^2 by layer for the part of each Bayesian quantity that surface
features and row identity cannot explain; dotted = same probe on labels shuffled within
condition. (e) Best-layer value from (a-d) next to how much of the model's buy-vs-guess
log-odds the same quantity explains beyond the same controls.
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from figures import style
from figures.fig_probes import OUT, RESIDUAL, SHORT, TARGETS, used


def main():
    style.setup()
    r = pd.read_csv(OUT / RESIDUAL)
    r = r[r.layer >= 1]  # layer 0 is the token embedding: identical decision token, R^2 = 0
    blue = style.COLORS["Qwen3-4B"]
    fig, grid = plt.subplots(1, 6, figsize=(style.FULL, 1.8),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.62, 1.05], "wspace": 0.18})
    grid[4].remove()  # room for panel e's row labels
    axes = [grid[0], grid[1], grid[2], grid[3], grid[5]]
    best = {}
    for i, (name, _) in enumerate(TARGETS):
        ax = axes[i]
        t = r[r.target == name]
        act = t[t.source == "activations"].sort_values("layer")
        shuf = t[t.source == "shuffled"].sort_values("layer")
        ax.plot(shuf.layer, shuf.score, color=style.REF, ls=":", lw=1.0)
        ax.plot(act.layer, act.score, color=blue, lw=1.1)
        best[name] = act.score.max()
        ax.set_title(SHORT[name])
        ax.set_xlim(1, 36)
        ax.set_xticks([1, 12, 24, 36])
        ax.set_ylim(-0.01, 0.35)
        ax.set_xlabel("Layer")
        if i:
            ax.tick_params(labelleft=False)
        style.letter(ax, "abcd"[i], x=-0.45 if i == 0 else -0.1)
    axes[0].set_ylabel("$R^2$ beyond surface\nfeatures")
    axes[0].legend(handles=[Line2D([], [], color=blue, lw=1.1, label="probe"),
                            Line2D([], [], color=style.REF, ls=":", label="shuffled")],
                   loc="upper left", handlelength=1.4, borderaxespad=0.1)
    # (e) encoded vs used
    ax = axes[4]
    u = used()
    names = [n for n, _ in TARGETS]
    y = range(len(names))
    ax.barh([k - 0.19 for k in y], [best[n] for n in names], height=0.36, color=blue, label="decodable")
    ax.barh([k + 0.19 for k in y], [u[n] for n in names], height=0.36, color="0.25", label="used for buying")
    for k, n in enumerate(names):
        ax.annotate(f"{u[n]:.2f}", (u[n], k + 0.19), xytext=(2, 0), textcoords="offset points",
                    va="center", fontsize=6)
    ax.set_yticks(list(y), [SHORT[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.35)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("$R^2$ beyond surface features")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.0), handlelength=1, borderaxespad=0.1, ncol=1)
    style.letter(ax, "e", x=-0.78, y=1.04)
    sns.despine(fig)
    print(style.save(fig, "fig_internal"))


if __name__ == "__main__":
    main()
