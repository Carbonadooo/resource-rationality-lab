"""Rebuild decisions.csv and settings-*.json from Shaoyu's Qwen3.5-9B thinking archives.

Run from the repository root after `git fetch origin`:
    python3 final_experiments/thinking_stopping/make_data.py
Reads results/qwen35-9b/qwen35-thinking100*.zip on origin/dev_shaoyu_qwen35 (commit d4aa132).
Prompts, reasoning text and replies are left in the archives.
"""
import io
import json
from pathlib import Path
import subprocess
import zipfile

import pandas as pd

HERE = Path(__file__).resolve().parent
REF = "d4aa132"
RUNS = {"T1.0": "qwen35-thinking100.zip",
        "A": "qwen35-thinking100-A-accuracy-34pct.zip",
        "B": "qwen35-thinking100-B-accuracy-48pct.zip"}
COLUMNS = ["run", "subset", "gpu", "run_id", "experiment_id", "gate", "cost", "framing", "step", "seen", "purchases", "action",
           "is_guess", "correct", "best_guess_probability", "possible_answers", "total_answers", "guess_consistent",
           "early_stop", "excess_buy", "planner_action", "thinking_tokens", "thinking_capped", "generated_tokens"]

frames = []
for run, name in RUNS.items():
    blob = subprocess.run(["git", "show", f"{REF}:results/qwen35-9b/{name}"], capture_output=True, check=True).stdout
    archive = zipfile.ZipFile(io.BytesIO(blob))
    turns = pd.read_csv(io.BytesIO(archive.read("turns.csv")))
    games = pd.read_csv(io.BytesIO(archive.read("games.csv")))[["run_id", "truth"]]
    d = turns.merge(games, on="run_id", validate="many_to_one")
    d["run"] = run
    # Runs A and B record the selection subset and GPU per decision; the T = 1.0 run used one GPU.
    if "subset" not in d:
        d["subset"] = ""
    if "gpu" not in d:
        d["gpu"] = json.loads(archive.read("settings.json"))["gpu"]
    d["purchases"] = d.seen - 1
    d["is_guess"] = d.action.str.startswith("guess")
    truth = d.truth.astype(str).str.strip("[]").str.replace(",", " ").str.split().map(sorted)
    matches = d.action.str[len("guess "):].str.split().map(sorted) == truth
    d["correct"] = pd.Series(matches, dtype="boolean").where(d.is_guess)  # empty for purchases
    frames.append(d[COLUMNS])
    settings = json.loads(archive.read("settings.json"))
    (HERE / f"settings-{run}.json").write_text(json.dumps(settings, indent=2) + "\n")
out = pd.concat(frames, ignore_index=True)
out.to_csv(HERE / "decisions.csv", index=False, lineterminator="\n")
print(out.groupby("run").agg(decisions=("step", "size"), games=("run_id", "nunique")))
