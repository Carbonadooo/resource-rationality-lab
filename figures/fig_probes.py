"""Figure: what Qwen3-4B's activations encode about the evidence, and what its choice uses.

Top row, per evidence quantity (small multiples, one encoding throughout):
  blue line   = out-of-fold R^2 of a linear probe at each layer (decision token)
  black dash  = R^2 from prompt-surface features alone (rows seen, price, wording, gate, # of 1-outputs)
  gray band   = probe on labels shuffled within condition (the condition-only floor)
Bottom row: the same probes on what surface features cannot explain (residualized
targets). Above zero means the network carries the Bayesian quantity beyond row
counting and the lexical price and wording cues.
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
TARGETS = [("Bayesian confidence", "confidence"), ("Answer entropy", "entropy_bits"),
           ("Info gain of next row", "eig_bits"), ("Value of buying", "value_of_buying")]
SHORT = {"Bayesian confidence": "Confidence", "Answer entropy": "Entropy",
         "Info gain of next row": "Info gain", "Value of buying": "Value of buying"}


def used():
    d = pd.read_csv(OUT / "decisions_full.csv")
    d = d[d.buy_logodds.notna()].reset_index(drop=True)
    S = surface_features(d)
    res = lambda y: y - LinearRegression().fit(S, y).predict(S)
    yb = res(d.buy_logodds.to_numpy(float))
    return {name: float(np.corrcoef(res(d[col].fillna(0).to_numpy(float)), yb)[0, 1] ** 2)
            for name, col in TARGETS}


def main():
    style.setup()
    raw = pd.read_csv(OUT / "probes.csv")
    resid = pd.read_csv(OUT / "probes_residual.csv")
    blue = style.COLORS["Qwen3-4B"]
    fig = plt.figure(figsize=(style.FULL, 2.9))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.15], wspace=0.35, hspace=0.55)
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
            if i == 0:
                ax.set_title(SHORT[name], loc="left", color=style.INK)
            else:
                ax.set_xlabel("Layer")
            if j == 0:
                ax.set_ylabel(ylab)
            else:
                ax.tick_params(labelleft=False)
    # Encoded vs used.
    ax = fig.add_subplot(gs[:, 4])
    u = used()
    enc = {name: resid[(resid.target == name) & (resid.source == "activations")].score.max()
           for name, _ in TARGETS}
    y = np.arange(len(TARGETS))
    ax.barh(y - 0.18, [enc[n] for n, _ in TARGETS], height=0.34, color=blue, label="decodable from activations")
    ax.barh(y + 0.18, [u[n] for n, _ in TARGETS], height=0.34, color=style.INK, label="explains buy choice")
    for k, (n, _) in enumerate(TARGETS):
        ax.annotate(f"{u[n]:.1%}", (u[n], k + 0.18), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=6.5, color=style.INK2)
    ax.set_yticks(y, [SHORT[n] for n, _ in TARGETS])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.45)
    ax.set_xlabel("$R^2$ beyond surface features")
    ax.set_title("Encoded vs. used", loc="left", color=style.INK)
    ax.legend(loc="lower right", handlelength=1, fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    print(style.save(fig, "fig_probes"))


if __name__ == "__main__":
    main()
