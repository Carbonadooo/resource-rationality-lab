"""Measure switch identification with all 16 rows visible and no purchase decision."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from . import run_local as local


def condition(think=False, encoding="digits"):
    """Name the output directory and run ID prefix for one decoding and encoding."""
    return "all16" + ("-think" if think else "") + ("" if encoding == "digits" else f"-{encoding}")


def full_information(run, think=False, encoding="digits"):
    """Convert the neutral condition to a single free, forced guess with its own ID."""
    prefix = condition(think, encoding) + ":"
    return dict(run, run_id=sha256((prefix + run["run_id"]).encode()).hexdigest(),
                initial_observations=16, max_purchases=0,
                payoff_text=("All 16 observations are provided for free. "
                             f"Correct answer reward: {run['reward_correct']}. "
                             f"Wrong answer reward: {run['reward_wrong']}."))


def cases(files, think=False, encoding="digits"):
    """Pair each puzzle with its private scorer once, preserving the original row order."""
    def index(name):
        trials = json.loads(files[name])["trials"]
        items = {(t["experiment_id"], t["gate"]): t for t in trials}
        if len(items) != len(trials):
            raise ValueError(f"Duplicate puzzles in {name}")
        return items

    trials, keys = index("manifest"), index("answer_key")
    runs = [r for r in json.loads(files["runs"])["runs"]
            if r["cost"] == 0 and r["framing"] == "neutral"]
    pairs = [(r["experiment_id"], r["gate"]) for r in runs]
    if not pairs or len(set(pairs)) != len(runs) or set(pairs) != trials.keys() or trials.keys() != keys.keys():
        raise ValueError("Expected one neutral condition and one key per puzzle")
    for pair, run in zip(pairs, runs):
        trial, key = trials[pair], keys[pair]
        rows = trial["experiment"]
        if (len(rows) != 16 or set(map(tuple, rows)) != set(product((0, 1), repeat=4))
                or len(key["outputs"]) != 16):
            raise ValueError(f"Incomplete truth table for {pair}")
        yield full_information(run, think, encoding), trial, key


def batch(bank, out, settings, limit=None):
    """Resume compatible checkpoints and refresh the summary after every answer."""
    files = {n: (bank / f"{n}.json").read_bytes() for n in ("runs", "manifest", "answer_key")}
    puzzles = list(cases(files, settings["think"], settings.get("encoding", "digits")))
    settings = dict(settings, condition="all16",
                    bank_sha256={n: sha256(v).hexdigest() for n, v in files.items()},
                    runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    shared_sha256=sha256(Path(local.__file__).read_bytes()).hexdigest())
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        local.lock_batch(lock)
        meta = out / "settings.json"
        if meta.exists() and json.loads(meta.read_text()) != settings:
            raise ValueError("Settings or bank changed. Choose a fresh --output directory.")
        local.save(meta, settings)
        records = out / "runs"
        records.mkdir(exist_ok=True)
        rows, pending = [], []
        for run, trial, key in puzzles:
            path = records / (run["run_id"] + ".json")
            if path.exists():
                rows.append(json.loads(path.read_text())["result"])
            else:
                pending.append((path, run, trial, key))
        csv = out / "results.csv"
        local.export(csv, rows)
        print(f"{len(rows)}/{len(puzzles)} already scored. Saving to {out}")
        failures = 0
        for path, run, trial, key in pending[:limit]:
            try:
                # With the entire table in the free prefix, play permits only a guess.
                row = local.play(path, run, trial, key, settings)
            except ValueError as exc:
                failures += 1
                with (out / "failures.jsonl").open("a") as stream:
                    print(json.dumps(dict(run_id=run["run_id"], error=str(exc))), file=stream)
                print(f"Unscored {run['run_id']}: {exc}")
                continue
            rows.append(row)
            local.export(csv, rows)
            print(f"{len(rows)}/{len(puzzles)} {row['experiment_id']} {row['gate']} "
                  f"correct={row['correct']} thinking_tokens={row['thinking_tokens']}")
        for gate in ("and", "and_or"):
            scores = [r["correct"] for r in rows if r["gate"] == gate]
            if scores:
                print(f"{gate}: {sum(scores)}/{len(scores)} correct ({sum(scores)/len(scores):.1%})")
        if failures:
            raise SystemExit(f"{failures} incomplete. See failures.jsonl and rerun to retry.")


def main():
    """Match the direct pilot's model and decoding options by default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--think", action="store_true",
                        help="Enable Qwen thinking with a larger token budget and separate results")
    parser.add_argument("--think-budget", type=int, default=7168,
                        help="Reasoning tokens before the answer is forced")
    parser.add_argument("--encoding", choices=local.ENCODINGS, default="digits",
                        help="Show evidence as a 0/1 table (digits) or plain sentences")
    parser.add_argument("--limit", type=int, help="Maximum number of unfinished puzzles to attempt")
    parser.add_argument("--output", type=Path, help="Use a separate checkpoint directory")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    bank = local.ROOT / "generated" / args.split
    mode = condition(args.think, args.encoding)
    out = args.output or local.ROOT / "data" / "qwen3-4b" / args.split / mode
    models = {m["name"]: m["digest"] for m in local.request("tags")["models"]}
    if local.MODEL not in models:
        parser.error(f"Install the model with ollama pull {local.MODEL}")
    settings = dict(model=local.MODEL, digest=models[local.MODEL], split=args.split,
                    ollama=local.request("version")["version"], think=args.think, top_logprobs=5,
                    encoding=args.encoding, force_answer=args.think, gpu=local.gpu(),
                    options=local.think_options(args.think_budget) if args.think else
                    dict(seed=42, temperature=0, num_ctx=4096, num_predict=128))
    batch(bank, out, settings, args.limit)


if __name__ == "__main__":
    main()
