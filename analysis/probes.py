"""Layerwise linear probes on decision activations, with two reference floors.

Probes are ridge regressions fit with puzzle-grouped 5-fold cross-validation
(folds split by `experiment_id`, so an ordering never appears in both train
and test). The ridge penalty is chosen per fold by exact leave-one-out error
on the training fold. Everything is solved in the dual with one eigendecomposition
per layer and fold, so all targets and penalties share the work.

Scores are out-of-fold R^2 for continuous targets and ROC AUC for binary ones.

Reference floors:
- shuffled: the same probe on targets permuted within condition (gate, price,
  framing). Anything at or below this is noise fitting.
- surface: a ridge model on prompt-surface features only (gate, price, framing,
  rows seen, purchases left, count of rows with output 1). A latent quantity is
  only interesting where the activation probe beats this.

`residual=True` probes what is left of a target after removing what the surface
features predict (fit within the training fold). This is the controlled test:
does the network carry the Bayesian quantity beyond row counting and the
lexical price and wording cues?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ALPHAS = np.logspace(1, 6, 11)

TARGETS = {
    # name: (column, kind, family)
    "Loss wording": ("is_loss", "binary", "prompt cue"),
    "Price": ("cost", "continuous", "prompt cue"),
    "Rows seen": ("seen", "continuous", "prompt cue"),
    "Bayesian confidence": ("confidence", "continuous", "evidence"),
    "Answer entropy": ("entropy_bits", "continuous", "evidence"),
    "Info gain of next row": ("eig_bits", "continuous", "evidence"),
    "Value of buying": ("value_of_buying", "continuous", "evidence"),
    "Optimal action is buy": ("optimal_buy", "binary", "evidence"),
    "Model buys": ("buy", "binary", "behavior"),
}


def surface_features(df: pd.DataFrame, strict: bool = False) -> np.ndarray:
    """Prompt-surface features. strict adds 32 row-identity indicators (which of the
    16 inputs are visible and their outputs), so a residual signal cannot be a
    lookup of specific rows."""
    ones = df["n_output_ones"].to_numpy(float)
    cols = [
        (df["gate"] == "and_or").to_numpy(float),
        df["cost"].to_numpy(float), (df["cost"] == 10).to_numpy(float),
        (df["framing"] == "loss").to_numpy(float), (df["framing"] == "gain").to_numpy(float),
        df["seen"].to_numpy(float), df["left"].to_numpy(float), ones,
        df["seen"].to_numpy(float) ** 2, ones ** 2, ones * df["seen"].to_numpy(float),
    ]
    base = np.column_stack(cols)
    gate = base[:, :1]
    out = np.column_stack([base, base * gate])  # let every surface cue differ by gate
    if strict:
        cols = [c for c in df.columns if c.startswith("row") and c[3:].split("_")[0].isdigit()]
        out = np.column_stack([out, df[cols].to_numpy(float)])
    return out


def _standardize(train, test):
    mu, sd = train.mean(0), train.std(0) + 1e-6
    return (train - mu) / sd, (test - mu) / sd


def _eig(Xtr):
    s, U = np.linalg.eigh(Xtr @ Xtr.T)
    return np.clip(s, 0, None), U


def _dual_ridge(Xtr, Xte, Ytr, eig=None):
    """Ridge with per-target LOO-selected penalty. Ytr is (n, t). Returns (m, t)."""
    s, U = eig if eig is not None else _eig(Xtr)
    ymu = Ytr.mean(0)
    Yc = Ytr - ymu
    UtY = U.T @ Yc
    best_err = np.full(Ytr.shape[1], np.inf)
    best_coef = np.zeros_like(Yc)
    U2 = U ** 2
    for a in ALPHAS:
        shrink = s / (s + a)
        fitted = U @ (shrink[:, None] * UtY)
        h = U2 @ shrink
        err = (((Yc - fitted) / (1 - h)[:, None]) ** 2).mean(0)
        better = err < best_err
        if better.any():
            best_coef[:, better] = U @ ((1 / (s + a))[:, None] * UtY[:, better])
            best_err[better] = err[better]
    return Xte @ (Xtr.T @ best_coef) + ymu


def _score(y, pred, kind):
    if kind == "binary":
        return roc_auc_score(y, pred) if len(np.unique(y)) == 2 else np.nan
    return r2_score(y, pred)


def _shuffled(y, strata, rng):
    out = y.copy()
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[idx] = y[rng.permutation(idx)]
    return out


def run(df: pd.DataFrame, states: np.ndarray, layers=None, residual=False,
        n_shuffle=2, seed=0, folds=5, strict=False) -> pd.DataFrame:
    """Return one row per (target, layer, source) with the out-of-fold score.

    Targets that share a row mask share one eigendecomposition per layer and fold."""
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    layers = range(states.shape[1]) if layers is None else layers
    groups = df["experiment_id"].to_numpy()
    strata = df["condition"].to_numpy()
    S = surface_features(df, strict)
    specs, rows = [], []
    for name, (col, kind, family) in TARGETS.items():
        if kind == "binary" and residual:
            continue  # residualizing a binary label is not meaningful for AUC
        keep = df[col].notna().to_numpy().copy()
        if name == "Loss wording":
            keep &= (df["cost"] > 0).to_numpy()  # wording only varies when rows cost points
        idx = np.flatnonzero(keep)
        y = df.loc[keep, col].to_numpy(float)
        Y = np.column_stack([y] + [_shuffled(y, strata[keep], rng) for _ in range(n_shuffle)])
        cv = list(GroupKFold(folds).split(idx, groups=groups[keep]))
        Y_tr, Y_te = [], []
        surf = np.zeros_like(y)
        for tr, te in cv:
            a, b = _standardize(S[idx[tr]], S[idx[te]])
            base = _dual_ridge(a, np.vstack([a, b]), Y[tr])
            surf[te] = base[len(tr):, 0]
            if residual:
                Y_tr.append(Y[tr] - base[:len(tr)])
                Y_te.append(Y[te] - base[len(tr):])
            else:
                Y_tr.append(Y[tr])
                Y_te.append(Y[te])
        rows.append({"target": name, "family": family, "kind": kind, "layer": -1, "source": "surface",
                     "score": 0.0 if residual else _score(y, surf, kind)})
        specs.append((name, kind, family, idx, cv, Y_tr, Y_te, keep.tobytes()))
    for layer in layers:
        cache = {}
        for name, kind, family, idx, cv, Y_tr, Y_te, key in specs:
            X = states[idx, layer].astype(np.float32)
            P = np.zeros((len(idx), Y_tr[0].shape[1]))
            T = np.zeros_like(P)
            for f, (tr, te) in enumerate(cv):
                Xtr, Xte = _standardize(X[tr], X[te])
                if (key, f) not in cache:
                    cache[key, f] = _eig(Xtr)
                P[te] = _dual_ridge(Xtr, Xte, Y_tr[f], cache[key, f])
                T[te] = Y_te[f]
            for j in range(P.shape[1]):
                rows.append({"target": name, "family": family, "kind": kind, "layer": layer,
                             "source": "activations" if j == 0 else "shuffled",
                             "score": _score(T[:, j], P[:, j], kind)})
    out = pd.DataFrame(rows)
    return (out.groupby(["target", "family", "kind", "layer", "source"], as_index=False)["score"]
            .mean())


def oof_predictions(df, states, layer, col, folds=5):
    """Out-of-fold probe predictions for one target at one layer (for scatter plots)."""
    df = df.reset_index(drop=True)
    keep = df[col].notna().to_numpy()
    idx = np.flatnonzero(keep)
    y = df.loc[keep, col].to_numpy(float)
    X = states[idx, layer].astype(np.float32)
    pred = np.full(len(df), np.nan)
    for tr, te in GroupKFold(folds).split(idx, groups=df["experiment_id"].to_numpy()[idx]):
        a, b = _standardize(X[tr], X[te])
        pred[idx[te]] = _dual_ridge(a, b, y[tr, None])[:, 0]
    return pred
