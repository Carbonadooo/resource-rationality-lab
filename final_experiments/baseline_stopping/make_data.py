"""Regenerate results.csv: baseline policies and Qwen3-4B direct (digits) at price 2 on the full bank.

Run from the repository root (uses configs/dataset.json and data/qwen3-4b/full/direct/results.csv):
    python3 final_experiments/baseline_stopping/make_data.py
"""
from contextlib import redirect_stdout
import importlib
from io import StringIO
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from vat.dataset import Config

b = importlib.import_module("vat.generate-baselines")
PRICE = 2
POLICIES = {"Immediate MAP": "Immediate maximum a posteriori guess", "Early stop": "Early stop", "Optimal": "Bayes-optimal DP"}

cfg = Config(**json.loads((ROOT / "configs" / "dataset.json").read_text())).validate()
qwen = pd.read_csv(ROOT / "data" / "qwen3-4b" / "full" / "direct" / "results.csv")
qwen = qwen[qwen.cost == PRICE]
replays = {f"Qwen3-4B direct ({framing})": {
    (r.experiment_id, r.gate, float(r.cost)): (int(r.purchases), tuple(json.loads(r.guess)))
    for r in qwen[qwen.framing == framing].itertuples()} for framing in ("gain", "loss")}
with redirect_stdout(StringIO()):
    rows = pd.DataFrame(b.evaluate(cfg, "full", costs=(PRICE,), replays=replays))
rows["policy"] = rows.policy.replace(POLICIES)
keep = list(POLICIES.values()) + list(replays)
rows = rows[rows.policy.isin(keep)]
rows["framing"] = rows.policy.str.extract(r"\((gain|loss)\)")[0].fillna("")
rows["policy"] = rows.policy.str.replace(r" \((gain|loss)\)", "", regex=True)
cols = ["policy", "framing", "experiment_id", "gate", "cost", "purchases", "observations", "guess", "correct",
        "credit", "confidence", "first_solvable"]
out = rows[cols].assign(guess=rows.guess.map(lambda g: " ".join(map(str, g))))
out.to_csv(HERE / "results.csv", index=False, lineterminator="\n")
print(out.groupby(["policy", "gate"]).size().unstack())
