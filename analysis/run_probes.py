"""Run layerwise probes (plain and surface-residualized) and save tidy CSVs."""
import time

from analysis import probes
from analysis.activations import load
from analysis.states import ROOT

OUT = ROOT / "analysis" / "out"

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    table, states = load("full")
    table.to_csv(OUT / "decisions_full.csv", index=False)
    import sys
    jobs = [("probes.csv", False, False), ("probes_residual.csv", True, False),
            ("probes_residual_strict.csv", True, True)]
    only = sys.argv[1:]
    for name, residual, strict in jobs:
        if only and name not in only:
            continue
        t0 = time.time()
        res = probes.run(table, states, residual=residual, n_shuffle=2, strict=strict)
        res.to_csv(OUT / name, index=False)
        print(name, round(time.time() - t0), "s", flush=True)
