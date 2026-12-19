"""Tidy per-puzzle outcomes for the paper figures, scored by the repo's Bayesian evaluator.

Model runs are replayed through `evaluate()` in `vat/generate-baselines.py`, so
model rows and policy rows share regret, expected points and the purchase count
at identical puzzle states. Gain and loss wordings become separate agents that
share the neutral zero-price condition, as in the paper.
"""
from __future__ import annotations

import ast
import importlib.util
import zipfile
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MODEL_RUNS = {
    # label: results.csv on the matched bank (14 purchases, one free row)
    "Qwen3-4B": ROOT / "data/qwen3-4b/full/direct/results.csv",
    "Qwen3.5-9B": ROOT / "results/qwen35-9b/full100/results.csv",
    # Shaoyu's thinking run B (temperature 0.6, no presence penalty), same 100 games as
    # the thinking-off run. Settings were picked on 20 of the 100 games; 37/80 held out correct.
    "Qwen3.5-9B thinking": (ROOT / "results/qwen35-9b/qwen35-thinking100-B-accuracy-48pct.zip",
                            "games.csv"),
}
POLICIES = ["Optimal", "Myopic", "Random"]


def _baselines():
    spec = importlib.util.spec_from_file_location("vat_baselines", ROOT / "vat" / "generate-baselines.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model_runs() -> pd.DataFrame:
    frames = []
    for label, path in MODEL_RUNS.items():
        if isinstance(path, tuple):
            with zipfile.ZipFile(path[0]) as z, z.open(path[1]) as f:
                df = pd.read_csv(f)
        else:
            df = pd.read_csv(path)
        df["model"] = label
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["guess"] = df["guess"].map(lambda g: tuple(ast.literal_eval(g)))
    return df


@lru_cache(None)
def outcomes(split: str = "full") -> pd.DataFrame:
    """One row per puzzle x price x agent. `framing` is gain/loss for priced model rows."""
    from vat.dataset import Config
    import json

    base = _baselines()
    config = Config(**json.loads((ROOT / "configs/dataset.json").read_text()))
    runs = model_runs()
    replays = {}
    for (model, framing), g in runs.groupby(["model", "framing"]):
        rec = {(r.experiment_id, r.gate, float(r.cost)): (int(r.purchases), r.guess) for r in g.itertuples()}
        targets = ["gain", "loss"] if framing == "neutral" else [framing]
        for f in targets:
            replays.setdefault(f"{model}|{f}", {}).update(rec)
    rows = pd.DataFrame(base.evaluate(config, split, costs=(0, 2, 10), replays=replays))
    parts = rows["policy"].str.split("|", expand=True)
    rows["agent"] = parts[0]
    rows["framing"] = parts[1].fillna("pooled") if 1 in parts else "pooled"
    rows.loc[rows["cost"] == 0, "framing"] = rows.loc[rows["cost"] == 0, "framing"].where(
        rows["agent"].isin(POLICIES), "neutral")
    # Neutral zero-price rows were replayed under both labels; keep one copy.
    rows = rows.drop_duplicates(["agent", "experiment_id", "gate", "cost", "framing"])
    return rows


if __name__ == "__main__":
    from figures.style import boot_mean

    o = outcomes()
    planner = o[o.agent == "Optimal"]
    print("Mean purchases by the optimal planner")
    print(planner.groupby(["gate", "cost"]).purchases.mean().unstack().round(2))
    q = o[(o.agent == "Qwen3-4B") & (o.cost > 0)]
    print("Qwen3-4B purchases, loss minus gain (paired 95% intervals)")
    for (gate, cost), group in q.groupby(["gate", "cost"]):
        pairs = group.pivot(index="experiment_id", columns="framing", values="purchases")
        if len(pairs) != 100 or pairs.isna().any().any():
            raise ValueError(f"Incomplete gain/loss pairs for {gate} at {cost}")
        pairs["diff"] = pairs.loss - pairs.gain
        mean, lo, hi = boot_mean(pairs.reset_index(), "diff", n=2000, seed=0)
        print(f"{gate} {cost:g}  {mean:.2f} [{lo:.2f}, {hi:.2f}]")
