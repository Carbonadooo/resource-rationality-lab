"""Strict probe and behavioral controls for Figure 6."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from analysis.probes import surface_features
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
