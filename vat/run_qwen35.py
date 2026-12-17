"""Run or export matched VAT questions using free-form Qwen3.5-9B responses."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from . import dataset, qwen35, run_local as local, run_reasoning


def load_bank(bank):
    return {name: (bank / f"{name}.json").read_bytes() for name in ("manifest", "answer_key", "runs")}


def cases(files, condition, encoding="digits"):
    """Preserve the team's trial order, task identities, labels and all16 control."""
    controls = list(run_reasoning.cases(files, False, encoding))
    index = {}
    for _, trial, key in controls:
        pair = trial["experiment_id"], trial["gate"]
        gate = pair[1]
        rows = list(zip(trial["experiment"], key["outputs"]))
        matches = [h for h in dataset.hs(gate)
                   if all(dataset.circuit(gate, h, x) == y for x, y in rows)]
        if len(matches) != 1 or list(dataset.answer(gate, matches[0])) != key["answer"]:
            raise ValueError(f"Invalid truth table or scoring key for {pair}")
        index[pair] = trial, key
    if condition == "all16":
        return controls

    selected, covered, ids = [], set(), set()
    for run in json.loads(files["runs"])["runs"]:
        pair = run["experiment_id"], run["gate"]
        trial, key = index[pair]
        start, cap = run["initial_observations"], run["max_purchases"]
        if start < 0 or cap < 0 or start + cap > 16:
            raise ValueError(f"Invalid reveal limit for {pair}")
        if run["run_id"] in ids or not re.fullmatch("[a-zA-Z0-9_-]{1,100}", run["run_id"]):
            raise ValueError("Unsafe or duplicate run ID")
        ids.add(run["run_id"])
        if condition == "resolved9":
            # A separate diagnostic, using one unambiguous prefix per target set.
            if run["cost"] != 0 or run["framing"] != "neutral":
                continue
            gate = run["gate"]
            prefix = list(zip(trial["experiment"][:9], key["outputs"][:9]))
            possible = {dataset.answer(gate, h) for h in dataset.hs(gate)
                        if all(dataset.circuit(gate, h, x) == y for x, y in prefix)}
            group = gate, tuple(key["answer"])
            if len(possible) != 1 or group in covered:
                continue
            covered.add(group)
            uid = sha256(f"resolved9:{encoding}:{run['run_id']}".encode()).hexdigest()
            run = dict(run, run_id=uid, initial_observations=9, max_purchases=0,
                       payoff_text=("Nine observations are provided for free. "
                                    f"Correct answer reward: {run['reward_correct']}. "
                                    f"Wrong answer reward: {run['reward_wrong']}."))
        else:
            run = local.encoded(run, encoding)
        selected.append((run, trial, key))
    return selected


def select(puzzles, args):
    filters = ("run_id", "experiment_id", "gate", "cost", "framing")
    matches = [p for p in puzzles if all(getattr(args, k) is None or p[0][k] == getattr(args, k)
                                         for k in filters)]
    if not matches:
        raise ValueError("No matching questions. Check split, condition, encoding and filters.")
    return matches[:args.limit]


def opening(case, encoding):
    """A shareable question with no key, private difficulty fields or future rows."""
    run, trial, key = case
    n = run["initial_observations"]
    visible = list(zip(trial["experiment"][:n], key["outputs"][:n]))
    prompt, choices = qwen35.decision(run, visible, encoding)
    return dict(run_id=run["run_id"], experiment_id=run["experiment_id"], gate=run["gate"],
                cost=run["cost"], framing=run["framing"], encoding=encoding,
                prompt=prompt, choices=choices)


def settings_for(args, files, binary):
    if not binary.is_file():
        raise ValueError("Missing llama-server. Run python -m vat.setup_qwen35 or set --server.")
    config = qwen35.CONFIG
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True,
                             check=True, timeout=30)
    version_text = (version.stdout + version.stderr).strip()
    return dict(model=config["model"], revision=config["revision"], digest=config["sha256"],
                filename=config["filename"], backend="llama.cpp", version=version_text,
                server_sha256=qwen35.digest(binary), gpu=local.gpu(), gpu_layers=args.gpu_layers,
                split=args.split, condition=args.condition, encoding=args.encoding,
                think=False, force_answer=False, parallel=args.parallel,
                options=qwen35.options(args.budget, args.seed),
                bank_sha256={k: sha256(v).hexdigest() for k, v in files.items()},
                source_sha256={Path(f).name: sha256(Path(f).read_bytes()).hexdigest()
                               for f in (__file__, local.__file__, run_reasoning.__file__, qwen35.__file__)})


def output_dir(args):
    mode = "direct"
    if args.condition == "all16":
        name = run_reasoning.condition(False, args.encoding)
    else:
        name = ("resolved9-" if args.condition == "resolved9" else "") + mode
        if args.encoding == "sentences":
            name += "-sentences"
    return args.output or local.ROOT / "data/qwen35-9b" / args.split / name


def batch(args, files, puzzles, chosen):
    out = output_dir(args)
    binary = qwen35.executable(args.server)
    settings = settings_for(args, files, binary)
    records = out / "runs"
    records.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        local.lock_batch(lock)
        meta = out / "settings.json"
        if meta.exists() and json.loads(meta.read_bytes()) != settings:
            raise ValueError("Settings, source or bank changed. Choose a fresh --output directory.")
        local.save(meta, settings)
        done = {}
        for run, _, _ in puzzles:
            path = records / (run["run_id"] + ".json")
            if path.exists():
                checkpoint = json.loads(path.read_bytes())
                if checkpoint["run"] != run:
                    raise ValueError("Mismatched checkpoint")
                if "result" in checkpoint:
                    done[run["run_id"]] = checkpoint["result"]

        def export():
            # Keep previous selections in the CSV when adding a new subset.
            local.export(out / "results.csv", [done[r["run_id"]] for r, _, _ in puzzles if r["run_id"] in done])

        export()
        pending = [p for p in chosen if p[0]["run_id"] not in done]
        print(f"{len(pending)} pending of {len(chosen)} selected. Saving to {out}", flush=True)
        if not pending:
            return
        failures = 0
        with qwen35.server(binary, args.model, out, settings["options"]["num_ctx"],
                           args.gpu_layers, args.parallel) as predict:
            def play(case):
                run, trial, key = case
                return local.play(records / (run["run_id"] + ".json"), run, trial, key, settings,
                                  decide=qwen35.decision, predict=predict)

            pool = ThreadPoolExecutor(args.parallel)
            try:
                tasks = {pool.submit(play, p): p[0] for p in pending}
                for future in as_completed(tasks):
                    run = tasks[future]
                    try:
                        result = future.result()
                    except local.Incomplete as exc:
                        failures += 1
                        with (out / "failures.jsonl").open("a", encoding="utf-8") as stream:
                            print(json.dumps(dict(run_id=run["run_id"], error=str(exc))), file=stream)
                        print(f"Unscored {run['run_id']}: {exc}", flush=True)
                        continue
                    done[run["run_id"]] = result
                    print(result["experiment_id"], result["gate"], result["framing"], result["cost"],
                          "purchases", result["purchases"], "correct", result["correct"],
                          "tokens", result["generated_tokens"], flush=True)
                    if len(done) % 10 == 0:
                        export()
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
                export()
        if failures:
            raise SystemExit(f"{failures} unscored. See failures.jsonl. Rerun to retry incomplete games.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", type=Path, default=local.ROOT / "generated", help="Parent of pilot/ and full/")
    ap.add_argument("--split", choices=("pilot", "full"), default="pilot")
    ap.add_argument("--condition", choices=("sequential", "all16", "resolved9"), default="sequential")
    ap.add_argument("--encoding", choices=local.ENCODINGS, default="digits")
    ap.add_argument("--experiment-id")
    ap.add_argument("--run-id")
    ap.add_argument("--gate", choices=("and", "and_or"))
    ap.add_argument("--framing", choices=("gain", "loss", "neutral"))
    ap.add_argument("--cost", type=float)
    ap.add_argument("--limit", type=int, help="First N matching conditions in bank order")
    ap.add_argument("--export-prompts", type=Path, help="Only export visible opening prompts to JSONL")
    ap.add_argument("--validate-only", action="store_true", help="Check inputs without a model")
    ap.add_argument("--model", type=Path, default=qwen35.default_model())
    ap.add_argument("--server", type=Path)
    ap.add_argument("--gpu-layers", default="auto", help="auto, all, or e.g. 0 for CPU")
    ap.add_argument("--parallel", type=int, choices=(1, 2, 3, 4), default=1)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--budget", type=int, help="Max generated tokens per decision, default 16384")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    if args.gpu_layers not in ("auto", "all") and not args.gpu_layers.isdecimal():
        ap.error("--gpu-layers expects auto, all or a nonnegative integer")
    try:
        qwen35.options(args.budget, args.seed)
        files = load_bank(args.bank / args.split)
        puzzles = cases(files, args.condition, args.encoding)
        chosen = select(puzzles, args)
        print(f"{len(chosen)}/{len(puzzles)} questions selected ({args.split}, {args.condition})", flush=True)
        if args.export_prompts:
            args.export_prompts.parent.mkdir(exist_ok=True, parents=True)
            with args.export_prompts.open("x", encoding="utf-8", newline="\n") as stream:
                for case in chosen:
                    print(json.dumps(opening(case, args.encoding)), file=stream)
            return
        if not args.validate_only:
            batch(args, files, puzzles, chosen)
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
