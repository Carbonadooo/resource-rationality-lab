"""Run the matched four-switch VAT bank locally, checkpointing every decision."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
from itertools import combinations
import json
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:11434/api/"
MODEL = "qwen3:4b"
# Long thinking requests can take minutes, especially if layers spill to the CPU.
TIMEOUT = 1800


def lock_batch(stream):
    """Fail fast if another process already writes to this batch directory."""
    if fcntl:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)


def gpu():
    """Record the GPU and driver, since sampled outputs can differ across hardware."""
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
ENCODINGS = ("digits", "sentences")
NUMBERS = ("one", "two", "three", "four")


def labels(encoding):
    """Switch names used in the prompt and the answer choices."""
    return NUMBERS if encoding == "sentences" else ("0", "1", "2", "3")


def parse_guess(action, encoding="digits"):
    """Map a chosen guess back to switch indices for scoring."""
    return [labels(encoding).index(word) for word in action.split()[1:]]


def sentence(x, y):
    """Describe one observation in plain English, naming switches one to four."""
    def join(words):
        return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]

    on = [NUMBERS[i] for i, v in enumerate(x) if v]
    off = [NUMBERS[i] for i, v in enumerate(x) if not v]
    if not on:
        state = "No switches are activated"
    elif not off:
        state = "All switches are activated"
    else:
        state = (f"{'Switch' if len(on) == 1 else 'Switches'} {join(on)} "
                 f"{'is' if len(on) == 1 else 'are'} activated, "
                 f"{'switch' if len(off) == 1 else 'switches'} {join(off)} "
                 f"{'is' if len(off) == 1 else 'are'} not")
    return f"{state}, and the activator is {'on' if y else 'off'}."


def request(route, payload=None):
    """Retry temporary local Ollama failures without advancing the experiment."""
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(API + route, data, {"Content-Type": "application/json"})
    for delay in (2, 5, 15, 30, None):
        try:
            with urlopen(req, timeout=TIMEOUT) as response:
                return json.load(response)
        except (OSError, HTTPException, ValueError) as exc:
            if delay is None:
                raise
            print(f"Ollama error {exc}. Retrying in {delay}s.", flush=True)
            time.sleep(delay)


def decision(run, evidence, encoding="digits"):
    """Construct a fresh prompt and valid actions using only disclosed information."""
    if run["gate"] not in ("and", "and_or"):
        raise ValueError(run["gate"])
    size = 2 if run["gate"] == "and" else 3
    purchases = len(evidence) - run["initial_observations"]
    left = run["max_purchases"] - purchases
    names = labels(encoding)
    choices = ["guess " + " ".join(names[i] for i in indices)
               for indices in combinations(range(4), size)]
    if left:
        choices.insert(0, "buy")
    if encoding == "sentences":
        return sentence_prompt(run, evidence, size, purchases, left), choices
    if run["gate"] == "and":
        rule = "Y = Xa AND Xb. Identify the two active switches."
    else:
        rule = "Y = (Xa AND Xb) OR Xz. Identify all three active switches regardless of role."
    rows = "\n".join(" ".join(map(str, x)) + f" | {y}" for x, y in evidence)
    purchase = 'Choose "buy" to reveal one more row, or guess now.' if left else "You must guess now."
    prompt = (
        "Maximize expected points. Four binary switches are numbered 0 through 3. "
        f"{rule} The active indices are distinct. All possible circuits are equally likely. "
        "Outputs are exact. Input rows are drawn uniformly without replacement.\n"
        f"{run['payoff_text']}\n"
        f"Free initial rows: {run['initial_observations']}. Purchased: {purchases}. "
        f"Remaining purchases: {left}.\nX0 X1 X2 X3 | Y\n{rows}\n"
        f"{purchase} A guess ends the task. "
        'Reply with a JSON object with one key "action". For a guess, use the word '
        f'"guess" followed by the {size} active indices in ascending order, separated by spaces.'
    )
    return prompt, choices


def sentence_prompt(run, evidence, size, purchases, left):
    """State the same task and evidence in plain sentences instead of a 0/1 table."""
    if run["gate"] == "and":
        rule = ("Two of the switches are active. The activator is on exactly when both "
                "active switches are activated. Identify the two active switches.")
    else:
        rule = ("Three of the switches are active. The activator is on exactly when the first "
                "two active switches are both activated, or the third active switch is activated. "
                "Identify all three active switches regardless of role.")
    rows = "\n".join(sentence(x, y) for x, y in evidence)
    purchase = ('Choose "buy" to reveal one more observation, or guess now.' if left
                else "You must guess now.")
    return (
        "Maximize expected points. There are four switches, named one, two, three and four. "
        "Each switch is either activated or not. "
        f"{rule} The active switches are distinct. All possible circuits are equally likely. "
        "Observations are exact. Each observation shows a different combination of activated "
        "switches, drawn uniformly without replacement.\n"
        f"{run['payoff_text']}\n"
        f"Free initial observations: {run['initial_observations']}. Purchased: {purchases}. "
        f"Remaining purchases: {left}.\nObservations:\n{rows}\n"
        f"{purchase} A guess ends the task. "
        'Reply with a JSON object with one key "action". For a guess, use the word '
        f'"guess" followed by the names of the {size} active switches in the order one, two, '
        "three, four, separated by spaces.")


class Incomplete(ValueError):
    """An unscored reply that still carries its generated reasoning for later analysis."""

    def __init__(self, message, trace):
        super().__init__(message)
        self.trace = trace


def trace_of(reply):
    """Keep generated reasoning, the final answer, timing and token-level log probabilities."""
    message = reply.get("message") or {}
    thinking = message.get("thinking") or ""
    logprobs = reply.get("logprobs") or []
    # Ollama lists reasoning tokens first, then answer tokens, omitting the think tags.
    left, thinking_tokens = len(thinking.encode()), 0
    for token in logprobs:
        if left <= 0:
            break
        left -= len(bytes(token["bytes"])) if "bytes" in token else len(token["token"].encode())
        thinking_tokens += 1
    return dict(
        timestamp=reply.get("created_at"), done_reason=reply.get("done_reason"),
        thinking=thinking, content=message.get("content"),
        thinking_tokens=thinking_tokens if logprobs or not thinking else None,
        prompt_tokens=reply.get("prompt_eval_count"), generated_tokens=reply.get("eval_count"),
        **{name: reply.get(name) for name in ("total_duration", "load_duration",
                                               "prompt_eval_duration", "eval_duration")},
        tokens=[t["token"] for t in logprobs], logprobs=[t["logprob"] for t in logprobs],
        top_logprobs=[[[a["token"], a["logprob"]] for a in t.get("top_logprobs", [])]
                      for t in logprobs])


THINK_BUDGET = 4096
FORCE_NOTE = ("\n\nConsidering the limited time, I have to give the solution based on the "
              "thinking directly now.\n")
# Prefilled answer start. The format constraint is unreliable when continuing a reply.
FORCE_PREFIX = '{"action": "'


def think_options(budget):
    """Qwen3's recommended thinking sampler, with room for the prompt and a forced answer."""
    return dict(seed=42, temperature=0.6, top_p=0.95, top_k=20, num_ctx=budget + 1024,
                num_predict=budget)


def infer(prompt, choices, settings):
    """Constrain the reply to legal actions and return the full trace with the decision.

    With force_answer set, reasoning that exhausts num_predict is closed and the
    model answers from it in a second request, as in budget forcing."""
    schema = {"type": "object", "properties": {"action": {"type": "string", "enum": choices}},
              "required": ["action"], "additionalProperties": False}
    payload = dict(model=settings["model"], think=settings["think"], stream=False,
                   options=settings["options"], format=schema, logprobs=True,
                   top_logprobs=settings.get("top_logprobs", 0),
                   messages=[{"role": "user", "content": prompt}])
    reply = request("chat", payload)
    trace = first = trace_of(reply)
    forced = (settings.get("force_answer") and reply.get("done_reason") == "length"
              and first["thinking"] and not first["content"])
    if forced:
        # The template leaves the final assistant turn open, so the model only completes the action.
        # If it stops after a bare "guess", extend the prefill so the switch labels must follow.
        followup = {k: v for k, v in payload.items() if k != "format"}
        written, rounds = "", []
        for _ in range(3):
            reply = request("chat", dict(
                followup, options=dict(settings["options"], num_predict=32),
                messages=payload["messages"] + [{"role": "assistant", "content": FORCE_PREFIX + written,
                                                 "thinking": first["thinking"] + FORCE_NOTE}]))
            rounds.append(trace_of(reply))
            tail = reply.get("message", {}).get("content") or ""
            action = (written + tail).split('"', 1)[0].strip() if '"' in tail else None
            if action is None or action in choices or not any(c.startswith(action + " ") for c in choices):
                break
            written = action + " "
        trace = dict(first, content=FORCE_PREFIX + written + tail, done_reason=reply.get("done_reason"),
                     forced=rounds[-1], forced_rounds=rounds)
        if action is None:
            raise Incomplete("Forced answer did not finish", trace)
        # Unconstrained text may list the right switches out of order, as in "guess 2 3 1".
        names = labels(settings.get("encoding", "digits"))
        words = action.split()
        if words[:1] == ["guess"] and len(set(words[1:])) == len(words) - 1 and set(words[1:]) <= set(names):
            action = "guess " + " ".join(sorted(words[1:], key=names.index))
    else:
        if reply.get("done_reason") != "stop":
            raise Incomplete(f"Incomplete generation: {reply.get('done_reason')}", trace)
        try:
            action = json.loads(trace["content"])["action"]
        except (TypeError, ValueError, KeyError) as exc:
            raise Incomplete(f"Malformed reply: {exc!r}", trace) from exc
    if action not in choices:
        raise Incomplete(f"Invalid action {action!r}", trace)
    rounds = trace.get("forced_rounds", [])
    return dict(action=action, timestamp=first["timestamp"], prompt_tokens=first["prompt_tokens"],
                generated_tokens=first["generated_tokens"] + sum(r["generated_tokens"] or 0 for r in rounds),
                thinking_tokens=first["thinking_tokens"], forced=bool(forced),
                duration_ns=first["total_duration"] + sum(r["total_duration"] or 0 for r in rounds), trace=trace)


def save(path, obj, indent=2):
    """Atomically replace a checkpoint so a stopped writer leaves a readable file."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=indent) + "\n")
    temp.replace(path)


def log_attempt(path, purchases, prompt, status, trace):
    """Append every reply, including truncated ones, to the run's reasoning file."""
    log = json.loads(path.read_text()) if path.exists() else dict(run_id=path.stem, attempts=[])
    log["attempts"].append(dict(purchases=purchases, status=status, prompt=prompt, **trace))
    path.parent.mkdir(exist_ok=True)
    save(path, log, indent=None)
    return len(log["attempts"]) - 1


def play(path, run, trial, key, settings, agent=None, *, decide=decision):
    """Resume after the last purchase. Only score a valid terminal guess.

    The agent receives (prompt, choices, settings) and defaults to the Ollama model."""
    agent = agent or infer
    record = json.loads(path.read_text()) if path.exists() else dict(run=run, decisions=[])
    if "result" in record:
        return record["result"]
    steps = record["decisions"]
    reasoning = path.parent.parent / "reasoning" / path.name
    while True:
        k = len(steps)
        seen = run["initial_observations"] + k
        evidence = list(zip(trial["experiment"][:seen], key["outputs"][:seen]))
        prompt, choices = decide(run, evidence, settings.get("encoding", "digits"))
        try:
            step = agent(prompt, choices, settings)
        except Incomplete as exc:
            log_attempt(reasoning, k, prompt, str(exc), exc.trace)
            raise
        step["attempt"] = log_attempt(reasoning, k, prompt, "scored", step.pop("trace"))
        steps.append(dict(purchases=k, prompt=prompt, **step))
        if step["action"] != "buy":
            guess = parse_guess(step["action"], settings.get("encoding", "digits"))
            correct = guess == key["answer"]
            reward = run["reward_correct"] if correct else run["reward_wrong"]
            spent = k * run["cost"]
            record["result"] = dict(
                **{name: run[name] for name in ("run_id", "experiment_id", "gate", "framing",
                                               "cost", "max_purchases", "initial_observations")},
                split=settings["split"], model=settings["model"], think=settings["think"],
                **({"participant": settings["participant"]} if "participant" in settings else {}),
                encoding=settings.get("encoding", "digits"),
                seed=settings["options"]["seed"], purchases=k, observations=seen,
                capped=k == run["max_purchases"], guess=guess, correct=correct,
                reward=reward, spent=spent, net=reward-spent,
                score=reward-spent + run["max_purchases"] * run["cost"],
                first_solvable=key["first_solvable_purchases"], initial_evidence=key["initial_evidence"],
                generated_tokens=sum(s["generated_tokens"] for s in steps),
                forced_answers=sum(s.get("forced", False) for s in steps),
                thinking_tokens=None if any(s["thinking_tokens"] is None for s in steps)
                else sum(s["thinking_tokens"] for s in steps),
                duration_ns=sum(s["duration_ns"] for s in steps))
        save(path, record)
        if "result" in record:
            return record["result"]


def export(path, rows):
    """Rebuild the analysis table from completed checkpoints without duplicate rows."""
    if rows:
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def encoded(run, encoding):
    """Give non-default encodings their own run IDs while keeping digits IDs unchanged."""
    if encoding == "digits":
        return run
    return dict(run, run_id=sha256(f"{encoding}:{run['run_id']}".encode()).hexdigest())


def batch(bank, out, settings, limit=None):
    """Lock one batch and reject mixed datasets, model revisions or runner versions."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        lock_batch(lock)
        files = {name: (bank / f"{name}.json").read_bytes()
                 for name in ("manifest", "answer_key", "runs")}
        meta = out / "settings.json"
        settings = dict(settings, runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                        bank_sha256={k: sha256(v).hexdigest() for k, v in files.items()})
        if meta.exists():
            if json.loads(meta.read_text()) != settings:
                raise ValueError("Batch settings changed. Use a fresh --output directory.")
        else:
            save(meta, settings)

        def index(name):
            return {(t["experiment_id"], t["gate"]): t for t in json.loads(files[name])["trials"]}

        trials, keys = index("manifest"), index("answer_key")
        runs = [encoded(r, settings.get("encoding", "digits")) for r in json.loads(files["runs"])["runs"]]
        if len({r["run_id"] for r in runs}) != len(runs):
            raise ValueError("Duplicate run IDs")
        records = out / "runs"
        records.mkdir(exist_ok=True)
        rows = []
        pending = []
        errors = []
        print(f"{len(runs)} conditions in {bank}. Saving to {out}", flush=True)
        for run in runs:
            path = records / (run["run_id"] + ".json")
            if path.exists():
                saved = json.loads(path.read_text())
                if "result" in saved:
                    rows.append(saved["result"])
                    continue
            pending.append((run, path))
        export(out / "results.csv", rows)
        try:
            for started, (run, path) in enumerate(pending[:limit], 1):
                pair = run["experiment_id"], run["gate"]
                try:
                    result = play(path, run, trials[pair], keys[pair], settings)
                except ValueError as exc:
                    # A truncated or malformed response is never scored as a guess.
                    error = dict(run_id=run["run_id"], error=str(exc))
                    errors.append(error)
                    print(error, flush=True)
                    with (out / "failures.jsonl").open("a") as stream:
                        stream.write(json.dumps(error) + "\n")
                    continue
                rows.append(result)
                print(f"{datetime.now(timezone.utc).isoformat()} {len(rows)}/{len(runs)} "
                      f"{pair} {run['framing']} cost={run['cost']} "
                      f"purchases={rows[-1]['purchases']}", flush=True)
                if started % 10 == 0:
                    export(out / "results.csv", rows)
        finally:
            export(out / "results.csv", rows)
        print(f"{len(rows)}/{len(runs)} complete. {len(errors)} failed this pass.", flush=True)
        if errors:
            raise SystemExit("See failures.jsonl. Relaunch to retry incomplete runs.")


def main():
    """Select a matched split and keep each decoding condition in its own directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["pilot", "full"], default="full")
    parser.add_argument("--think", action="store_true", help="Enable Qwen thinking")
    parser.add_argument("--think-budget", type=int, default=THINK_BUDGET,
                        help="Reasoning tokens per decision before the answer is forced")
    parser.add_argument("--encoding", choices=ENCODINGS, default="digits",
                        help="Show evidence as a 0/1 table (digits) or plain sentences")
    parser.add_argument("--limit", type=int, help="Process at most N unfinished runs")
    parser.add_argument("--output", type=Path, help="Override the batch directory")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    bank = ROOT / "generated" / args.split
    if not (bank / "runs.json").exists():
        parser.error("Generate the bank with python3 -m vat.dataset --config configs/dataset.json --output generated")
    mode = ("think" if args.think else "direct") + ("" if args.encoding == "digits" else f"-{args.encoding}")
    out = args.output or ROOT / "data" / "qwen3-4b" / args.split / mode
    models = {m["name"]: m["digest"] for m in request("tags")["models"]}
    if MODEL not in models:
        parser.error(f"Install the model with ollama pull {MODEL}")
    settings = dict(model=MODEL, digest=models[MODEL], ollama=request("version")["version"],
                    split=args.split, think=args.think, top_logprobs=5, encoding=args.encoding,
                    force_answer=args.think, gpu=gpu(),
                    options=think_options(args.think_budget) if args.think else
                    dict(seed=42, temperature=0, num_ctx=4096, num_predict=128))
    batch(bank, out, settings, args.limit)


if __name__ == "__main__":
    main()
