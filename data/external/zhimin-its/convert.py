"""Convert Zhimin Hu's Inference-Time-Scale-Adaptation pickles into compact CSV files.

Usage, from this directory:
    git clone https://github.com/Paleuna/Inference-Time-Scale-Adaptation.git /tmp/its
    python3 convert.py /tmp/its

Only load pickles from a trusted checkout: unpickling can execute code.
Raw model responses and judge explanations are left in the source repository.
"""
import argparse
import csv
import json
from pathlib import Path
import pickle

PREFIX = "2_vars_adaptive_sample_5_"
HERE = Path(__file__).resolve().parent


def load(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def key_of(function, row):
    """Items are unique by function, variable count, extra trials and sample number."""
    return function, int(row["num_vars"]), int(row["trials_delta"]), int(row["id"])


def ints(values):
    return [int(v) for v in values]


def function_of(name, functions, prefix):
    """Match the longest function name so A_AND_B never claims A_AND_(NOT_B) files."""
    return next(f for f in sorted(functions, key=len, reverse=True) if name.startswith(f"{prefix}{f}_"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Checkout of Paleuna/Inference-Time-Scale-Adaptation")
    root = parser.parse_args().source
    functions = sorted(p.name[len(PREFIX):-len(".pkl")] for p in (root / "dataset").glob(PREFIX + "*.pkl"))
    items = {}
    for function in functions:
        for row in load(root / "dataset" / f"{PREFIX}{function}.pkl"):
            items[key_of(function, row)] = dict(
                function=function, sample=int(row["id"]), num_vars=int(row["num_vars"]),
                num_trials=int(row["num_trials"]), trials_delta=int(row["trials_delta"]),
                difficulty_ratio=float(row["difficulty_ratio"]),
                ground_truth=json.dumps(ints(row["ground_truth"])),
                inputs=json.dumps([ints(x) for x in row["inputs"]]),
                outcomes=json.dumps(ints(row["outcomes"])))

    labels = {}
    for folder in sorted((root / "analyzed_trajectory").iterdir()):
        condition = folder.name.removeprefix("analyzed_")
        for path in folder.glob("*.pkl"):
            function = function_of(path.name, functions, "analyzed_" + PREFIX)
            for row in load(path):
                labels[(condition, *key_of(function, row))] = row["strategy_type"]

    trajectories = []
    for folder in sorted(p for p in (root / "model_trajectory").iterdir() if p.is_dir()):
        for path in sorted(folder.glob("*.pkl")):
            function = function_of(path.name, functions, PREFIX)
            for row in load(path):
                key = key_of(function, row)
                assert json.dumps([ints(x) for x in row["inputs"]]) == items[key]["inputs"], (folder.name, key)
                prediction = row["parsed_prediction"]
                # Free-response predictions are sets; forced answers keep their stated order.
                prediction = sorted(ints(prediction)) if isinstance(prediction, set) else ints(prediction or [])
                trajectories.append(dict(
                    condition=folder.name, model_name=row["model_name"], function=function,
                    num_vars=key[1], trials_delta=key[2], sample=key[3],
                    prediction=json.dumps(prediction), is_correct=bool(row["is_correct"]),
                    char_count=int(row["char_count"]),
                    strategy_type=labels.get((folder.name, *key), "")))

    assert len(items) == 300 * len(functions), len(items)
    for name, rows in (("items.csv", list(items.values())), ("trajectories.csv", trajectories)):
        with (HERE / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
