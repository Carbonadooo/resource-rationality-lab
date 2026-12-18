"""Figure: what Qwen3-4B's activations encode about the evidence, and what its choice uses.

Top row, per evidence quantity (small multiples, one encoding throughout):
  blue line   = out-of-fold R^2 of a linear probe at each layer (decision token)
  black dash  = R^2 from prompt-surface features alone (rows seen, price, wording, gate, # of 1-outputs)
  gray band   = probe on labels shuffled within condition (the condition-only floor)
Bottom row: the same probes on what surface features and the identity of every
visible row cannot explain (residualized targets). Above zero means the network
carries the Bayesian quantity beyond row counting, lexical price and wording cues,
and a lookup of which specific rows are shown.
Right column: how much of the model's buy-vs-guess preference each quantity explains
beyond surface features (partial R^2). Encoded (bottom curves) vs used (bars).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from analysis.probes import surface_features
from figures import style
from figures.data import ROOT

OUT = ROOT / "analysis" / "out"
# Residual control: surface features plus 32 row-identity indicators (see analysis/probes.py).
RESIDUAL = "probes_residual_strict.csv"
TARGETS = [("Bayesian confidence", "confidence"), ("Answer entropy", "entropy_bits"),
           ("Info gain of next row", "eig_bits"), ("Value of buying", "value_of_buying")]
SHORT = {"Bayesian confidence": "Confidence", "Answer entropy": "Entropy",
         "Info gain of next row": "Info gain", "Value of buying": "Value of buying"}


def used():
    d = pd.read_csv(OUT / "decisions_full.csv")
    d = d[d.buy_logodds.notna()].reset_index(drop=True)
    S = surface_features(d, strict=True)
    res = lambda y: y - LinearRegression().fit(S, y).predict(S)
    yb = res(d.buy_logodds.to_numpy(float))
    return {name: float(np.corrcoef(res(d[col].fillna(0).to_numpy(float)), yb)[0, 1] ** 2)
            for name, col in TARGETS}


def main():
    style.setup()
    raw = pd.read_csv(OUT / "probes.csv")
    resid = pd.read_csv(OUT / RESIDUAL)
    blue = style.COLORS["Qwen3-4B"]
    fig = plt.figure(figsize=(style.FULL, 2.9))
    gs = fig.add_gridspec(2, 4, wspace=0.12, hspace=0.5)
    for j, (name, _) in enumerate(TARGETS):
        for i, (df, ylab) in enumerate(((raw, "Probe $R^2$"), (resid, "$R^2$ beyond surface"))):
            ax = fig.add_subplot(gs[i, j])
            t = df[df.target == name]
            act = t[t.source == "activations"].sort_values("layer")
            shuf = t[t.source == "shuffled"].sort_values("layer")
            ax.fill_between(shuf.layer, 0, shuf.score.clip(lower=0), color="#ececec", lw=0, zorder=0)
            if i == 0:
                surf = t[t.source == "surface"].score.iloc[0]
                ax.axhline(surf, color=style.INK, lw=1.0, ls=(0, (3, 2)), zorder=1)
            else:
                ax.axhline(0, color=style.INK2, lw=0.6)
            ax.plot(act.layer, act.score, color=blue, lw=1.4, zorder=2)
            best = act.loc[act.score.idxmax()]
            ax.plot([best.layer], [best.score], "o", color=blue, ms=3.5, zorder=3)
            ax.set_xlim(0, 36)
            ax.set_xticks([0, 12, 24, 36])
            ax.set_ylim(*( (0, 1) if i == 0 else (-0.05, 0.45)))
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            if i == 0 and j == 0:  # one-time key, labels in text ink next to their marks
                ax.annotate("probe on activations", (8, act.set_index("layer").score.get(8, .4)),
                            xytext=(0, 9), textcoords="offset points", fontsize=6.5, color=style.INK)
                ax.annotate("surface features only", (14, surf), xytext=(0, -8), textcoords="offset points",
                            fontsize=6.5, color=style.INK, va="top")
                ax.annotate("shuffled floor", (14, 0.03), fontsize=6.5, color=style.INK2)
            if i == 0:
                ax.set_title(SHORT[name], loc="left", color=style.INK)
            else:
                ax.set_xlabel("Layer")
            if j == 0:
                ax.set_ylabel(ylab)
            else:
                ax.tick_params(labelleft=False)
    print(style.save(fig, "fig_probes"))


def encoded_vs_used():
    """Column figure: best residual probe R^2 vs partial R^2 of the model's buy preference."""
    style.setup()
    resid = pd.read_csv(OUT / RESIDUAL)
    u = used()
    enc = {n: resid[(resid.target == n) & (resid.source == "activations")].score.max() for n, _ in TARGETS}
    fig, ax = plt.subplots(figsize=(style.COLUMN, 1.55))
    y = np.arange(len(TARGETS))
    ax.barh(y - 0.19, [enc[n] for n, _ in TARGETS], height=0.36, color=style.COLORS["Qwen3-4B"])
    ax.barh(y + 0.19, [u[n] for n, _ in TARGETS], height=0.36, color=style.INK)
    for k, (n, _) in enumerate(TARGETS):
        ax.annotate(f"{enc[n]:.2f}", (enc[n], k - 0.19), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=6.5, color=style.INK2)
        ax.annotate(f"{u[n]:.3f}", (u[n], k + 0.19), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=6.5, color=style.INK2)
    k0 = 1  # direct labels on the entropy pair instead of a legend
    ax.annotate("decodable from activations (best layer)", (enc[TARGETS[k0][0]], k0 - 0.19), xytext=(24, 0),
                textcoords="offset points", va="center", fontsize=6.5, color=style.INK)
    ax.annotate("explains the model's buy choice", (u[TARGETS[k0][0]], k0 + 0.19), xytext=(24, 0),
                textcoords="offset points", va="center", fontsize=6.5, color=style.INK)
    ax.set_yticks(y, [SHORT[n] for n, _ in TARGETS])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.75)
    ax.set_xticks([0, .2, .4])
    ax.set_xlabel("$R^2$ beyond surface features")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    print(style.save(fig, "fig_encoded_used"))


if __name__ == "__main__":
    main()
    encoded_vs_used()
