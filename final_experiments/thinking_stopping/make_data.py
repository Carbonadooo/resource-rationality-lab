"""Rebuild decisions.csv and settings-*.json from Shaoyu's Qwen3.5-9B thinking archives.

Run from the repository root:
    python3 final_experiments/thinking_stopping/make_data.py
Reads the three checked-in 100-game archives under results/qwen35-9b/.
Prompts, reasoning text and replies are left in the archives.
"""
import io
import json
from pathlib import Path
import zipfile

import pandas as pd

HERE = Path(__file__).resolve().parent
ARCHIVES = HERE.parents[1] / "results" / "qwen35-9b"
RUNS = {"T1.0": "qwen35-thinking100.zip",
        "A": "qwen35-thinking100-A-accuracy-34pct.zip",
        "B": "qwen35-thinking100-B-accuracy-48pct.zip"}
COLUMNS = ["run", "subset", "gpu", "run_id", "experiment_id", "gate", "cost", "framing", "step", "seen", "purchases", "action",
           "is_guess", "correct", "best_guess_probability", "possible_answers", "total_answers", "guess_consistent",
           "early_stop", "excess_buy", "planner_action", "thinking_tokens", "thinking_capped", "generated_tokens"]

frames = []
for run, name in RUNS.items():
    with zipfile.ZipFile(ARCHIVES / name) as archive:
        turns = pd.read_csv(io.BytesIO(archive.read("turns.csv")))
        games = pd.read_csv(io.BytesIO(archive.read("games.csv")))[["run_id", "truth"]]
        settings = json.loads(archive.read("settings.json"))
    d = turns.merge(games, on="run_id", validate="many_to_one")
    d["run"] = run
    # Runs A and B record the selection subset and GPU per decision; the T = 1.0 run used one GPU.
    if "subset" not in d:
        d["subset"] = ""
    if "gpu" not in d:
        d["gpu"] = settings["gpu"]
    d["purchases"] = d.seen - 1
    d["is_guess"] = d.action.str.startswith("guess")
    truth = d.truth.astype(str).str.strip("[]").str.replace(",", " ").str.split().map(sorted)
    matches = d.action.str[len("guess "):].str.split().map(sorted) == truth
    d["correct"] = pd.Series(matches, dtype="boolean").where(d.is_guess)  # empty for purchases
    frames.append(d[COLUMNS])
    (HERE / f"settings-{run}.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8", newline="\n")
out = pd.concat(frames, ignore_index=True)
out.to_csv(HERE / "decisions.csv", index=False, lineterminator="\n")
print(out.groupby("run").agg(decisions=("step", "size"), games=("run_id", "nunique")))
