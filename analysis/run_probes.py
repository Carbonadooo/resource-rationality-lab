"""Refit the grouped, surface-adjusted probes reported in Figure 6."""
import warnings

import sklearn

from analysis import probes
from analysis.activations import load
from analysis.states import ROOT


if __name__ == "__main__":
    if sklearn.__version__ != "1.9.0":
        warnings.warn(
            "The paper replay was verified with scikit-learn 1.9.0. Other versions "
            "can assign tied group sizes to different folds. See README.md."
        )
    table, states = load("full")
    result = probes.run(table, states, residual=True, n_shuffle=2, strict=True)
    out = ROOT / "analysis" / "out"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "decisions_full.csv", index=False, lineterminator="\n")
    result.to_csv(out / "probes_residual_strict.csv", index=False, lineterminator="\n")
    scores = result[(result.source == "activations") & (result.layer > 0)]
    print(scores.groupby("target").score.max().round(3))
