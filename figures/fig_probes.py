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
import seaborn as sns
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
    from matplotlib.lines import Line2D
    style.setup()
    raw = pd.read_csv(OUT / "probes.csv")
    resid = pd.read_csv(OUT / RESIDUAL)
    blue = style.COLORS["Qwen3-4B"]
    fig, axes = plt.subplots(2, 4, figsize=(style.FULL, 3.0), sharex=True, sharey="row")
    for j, (name, _) in enumerate(TARGETS):
        for i, df in enumerate((raw, resid)):
            ax = axes[i, j]
            t = df[df.target == name]
            t = t[(t.layer >= 1) | (t.source == "surface")]  # layer 0 is the token embedding: identical decision token, R^2 = 0
            act = t[t.source == "activations"].sort_values("layer")
            shuf = t[t.source == "shuffled"].sort_values("layer")
            ax.plot(shuf.layer, shuf.score, color=style.REF, ls=":", lw=1.0)
            if i == 0:
                ax.axhline(t[t.source == "surface"].score.iloc[0], color="black", ls="--", lw=0.9)
            ax.plot(act.layer, act.score, color=blue, lw=1.2)
            ax.set_xlim(1, 36)
            ax.set_xticks([1, 12, 24, 36])
            if j == 0:
                style.letter(ax, "ab"[i], x=-0.42)
            if i == 0:
                ax.set_title(SHORT[name])
            else:
                ax.set_xlabel("Layer")
    axes[0, 0].set_ylim(0, 1)
    axes[1, 0].set_ylim(-0.02, 0.4)
    axes[0, 0].set_ylabel("Probe $R^2$")
    axes[1, 0].set_ylabel("$R^2$ after removing\nsurface features")
    handles = [Line2D([], [], color=blue, lw=1.2, label="linear probe on activations"),
               Line2D([], [], color="black", ls="--", lw=0.9, label="surface features only"),
               Line2D([], [], color=style.REF, ls=":", lw=1.0, label="probe, shuffled labels")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3)
    sns.despine(fig)
    fig.tight_layout(h_pad=0.8, w_pad=0.5)
    print(style.save(fig, "fig_probes"))


def encoded_vs_used():
    """Column figure: best residual probe R^2 vs partial R^2 of the model's buy preference."""
    style.setup()
    resid = pd.read_csv(OUT / RESIDUAL)
    u = used()
    rows = []
    for n, _ in TARGETS:
        rows.append({"quantity": SHORT[n], "measure": "Decodable from activations",
                     "r2": resid[(resid.target == n) & (resid.source == "activations")].score.max()})
        rows.append({"quantity": SHORT[n], "measure": "Explains buy choice", "r2": u[n]})
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(style.COLUMN, 1.8))
    sns.barplot(data=d, x="quantity", y="r2", hue="measure",
                palette=[style.COLORS["Qwen3-4B"], "0.25"], width=0.7, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=6, padding=1)
    ax.set_xlabel("")
    ax.set_ylabel("$R^2$ after removing\nsurface features")
    ax.set_ylim(0, 0.4)
    ax.legend(title=None, loc="upper left")
    sns.despine(ax=ax)
    print(style.save(fig, "fig_encoded_used"))


if __name__ == "__main__":
    main()
    encoded_vs_used()
