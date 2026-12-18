"""Style specimens: the same content drawn in six common paper house styles.

Content is fixed (left: rows bought by price, AND and AND-OR; right: residual probe
R^2 by layer for entropy and value of buying) so only the style varies.
Writes figures/out/moodboard/<style>.png.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from figures import style
from figures.data import outcomes, ROOT

OUT = style.OUT / "moodboard"
AGENTS = ["Optimal", "Qwen3-4B", "Qwen3.5-9B"]
MARKERS = {"Optimal": "s", "Qwen3-4B": "o", "Qwen3.5-9B": "D"}
PRICES = [0, 2, 10]
CB = sns.color_palette("colorblind")
SANS = ["Helvetica", "Arial", "DejaVu Sans"]
TIMES = ["Times New Roman", "Times", "DejaVu Serif"]
BASE = {"pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "legend.frameon": False,
        "mathtext.fontset": "custom", "errorbar.capsize": 2}


def data():
    o = outcomes()
    stats = {}
    for gate in ("and", "and_or"):
        for a in AGENTS:
            d = o[(o.gate == gate) & (o.agent == a)]
            stats[gate, a] = [style.boot_mean(d[d.cost == c], "purchases") for c in PRICES]
    r = pd.read_csv(ROOT / "analysis/out/probes_residual_strict.csv")
    probes = {n: r[(r.target == n) & (r.source == s)].sort_values("layer")
              for n in ("Answer entropy", "Value of buying") for s in ("activations", "shuffled")
              for n, s in [(n, s)]}
    probes = {(n, s): r[(r.target == n) & (r.source == s)].sort_values("layer")
              for n in ("Answer entropy", "Value of buying") for s in ("activations", "shuffled")}
    return stats, probes


STYLES = {
    # name: (description, rc, options)
    "current": ("Current draft: seaborn paper, ticks, Times",
                dict(sns_style="ticks", font=TIMES, palette=CB), dict()),
    "nature": ("Nature / Science: Helvetica 7 pt, bold a/b panel letters, no panel titles, thin axes",
               dict(sns_style="ticks", font=SANS, palette=CB, size=7, lw_axes=0.5),
               dict(letters="lower", titles=False)),
    "ggplot_bw": ("ggplot2 theme_bw (common in CogSci/psych): Arial, grey facet strips, boxed panels, light grid",
                  dict(sns_style="whitegrid", font=SANS, palette=sns.color_palette("Set1"), box=True),
                  dict(strips=True, legend="right")),
    "ggplot_classic": ("ggplot2 theme_classic: Arial, L-shaped axes, no grid, legend at right",
                       dict(sns_style="ticks", font=SANS, palette=sns.color_palette("Dark2")),
                       dict(legend="right")),
    "ml_whitegrid": ("ML conference matplotlib: seaborn whitegrid, sans, boxed legend",
                     dict(sns_style="whitegrid", font=SANS, palette=sns.color_palette("tab10"), box=True),
                     dict(legend_frame=True)),
    "scienceplots": ("SciencePlots 'science' look: serif, ticks inward on all four sides, minor ticks",
                     dict(sns_style="ticks", font=TIMES, palette=CB, inward=True), dict()),
}


def apply(rc):
    mpl.rcdefaults()
    sns.set_theme(context="paper", style=rc["sns_style"], font="sans-serif" if rc["font"] is SANS else "serif",
                  rc={**BASE, "font.sans-serif": SANS, "font.serif": TIMES})
    size = rc.get("size", 8)
    mpl.rcParams.update({"font.size": size, "axes.titlesize": size, "axes.labelsize": size,
                         "xtick.labelsize": size - 1, "ytick.labelsize": size - 1, "legend.fontsize": size - 1,
                         "axes.linewidth": rc.get("lw_axes", 0.6), "lines.linewidth": 1.0,
                         "mathtext.rm": rc["font"][0], "mathtext.it": rc["font"][0] + ":italic"})
    if rc.get("inward"):
        mpl.rcParams.update({"xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                             "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True,
                             "axes.spines.top": True, "axes.spines.right": True})
    if rc["sns_style"] == "whitegrid":
        mpl.rcParams.update({"grid.linewidth": 0.5, "grid.color": "0.88", "axes.edgecolor": "0.3"})


def specimen(name, stats, probes):
    desc, rc, opt = STYLES[name]
    apply(rc)
    pal = rc["palette"]
    colors = {"Optimal": "black", "Qwen3-4B": pal[0], "Qwen3.5-9B": pal[1]}
    fig, axes = plt.subplots(1, 4, figsize=(style.FULL, 1.75), gridspec_kw={"wspace": 0.42})
    titles = ["AND", "AND–OR", "Answer entropy", "Value of buying"]
    for k, gate in enumerate(("and", "and_or")):
        ax = axes[k]
        for i, a in enumerate(AGENTS):
            s = stats[gate, a]
            m = np.array([x[0] for x in s])
            err = np.array([[x[0] - x[1] for x in s], [x[2] - x[0] for x in s]])
            ax.errorbar(np.arange(3) + (i - 1) * 0.12, m, yerr=err, color=colors[a], marker=MARKERS[a], ms=3.5,
                        lw=1.0, elinewidth=0.7, label=a)
        ax.set_xticks(range(3), PRICES)
        ax.set_xlim(-0.4, 2.4)
        ax.set_ylim(-0.3, 8)
        ax.set_xlabel("Price per row")
        if k == 0:
            ax.set_ylabel("Rows bought")
    for k, n in enumerate(("Answer entropy", "Value of buying")):
        ax = axes[2 + k]
        a, s = probes[n, "activations"], probes[n, "shuffled"]
        ax.plot(a.layer, a.score, color=pal[0], label="Probe")
        ax.plot(s.layer, s.score, color="0.55", ls=":", label="Shuffled labels")
        ax.set_xlim(0, 36)
        ax.set_xticks([0, 12, 24, 36])
        ax.set_ylim(-0.02, 0.35)
        ax.set_xlabel("Layer")
        if k == 0:
            ax.set_ylabel("$R^2$ beyond surface")
    for ax, t in zip(axes, titles):
        if opt.get("strips"):
            ax.set_title(t, fontsize=mpl.rcParams["axes.titlesize"], backgroundcolor="0.85", pad=4)
        elif opt.get("titles", True):
            ax.set_title(t)
    if opt.get("letters"):
        for ax, l in zip(axes, "abcd"):
            ax.text(-0.32, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=8, va="bottom")
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    if opt.get("legend") == "right":
        fig.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.91, 0.5))
    else:
        fig.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=5,
                   frameon=opt.get("legend_frame", False))
    if rc["sns_style"] == "ticks" and not rc.get("inward"):
        sns.despine(fig)
    if rc.get("box"):
        for ax in axes:
            for sp in ax.spines.values():
                sp.set_visible(True)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    return desc


if __name__ == "__main__":
    stats, probes = data()
    for name in STYLES:
        print(name, "—", specimen(name, stats, probes))
