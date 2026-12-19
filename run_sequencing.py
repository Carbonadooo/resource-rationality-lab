"""Play four-variable sequencing tasks locally. Use the original letter bank described in README.md."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from time import monotonic
from uuid import uuid4

from play_qwen import load_qwen

GATES = {
    "AND": (2, "Output = X AND Y, where X and Y are two distinct inputs. Each of the six unordered pairs is equally likely."),
    "AND_OR": (3, "Output = (X AND Y) OR Z, with three distinct inputs. Each of the four sets is equally likely. "
                  "Within a set, each input is equally likely to be Z. Guess the set only."),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def matched_experiments(manifest, trials):
    """Join private feedback locally. Only visible rows are passed to decision()."""

    def index(items):
        by_key = {(t["experiment_id"], t["gate"]): t for t in items}
        if len(items) != len(by_key):
            raise ValueError("Duplicate experiment and gate")
        return by_key

    answers = index(read_json(manifest.with_name("answer_key.json"))["trials"])
    experiments = index(trials)
    if experiments.keys() != answers.keys():
        raise ValueError("Manifest and answer key cover different tasks")
    joined = {}
    for key, trial in experiments.items():
        answer = answers[key]
        rows = list(zip(map(tuple, trial["experiment"]), answer["outputs"], strict=True))
        observations = [{"inputs": list(x), "output": y} for x, y in rows]
        initial = trial["initial_observations"]
        if initial != observations[:len(initial)]:
            raise ValueError(f"Invalid free observations for {key}")
        if len(rows) != 16 or len(dict(rows)) != 16 or any(len(x) != 4 or
                any(v not in (0, 1) for v in x) for x, _ in rows):
            raise ValueError(f"Invalid input permutation for {key}")
        if relevant_inputs(rows) != sorted(answer["answer"]):
            raise ValueError(f"Answer key disagrees with outputs for {key}")
        joined[key] = {"gate": key[1], "observations": observations, "free": len(initial)}
    return joined


def load_tasks(manifest, runs_file):
    metadata = read_json(manifest)
    runs = read_json(runs_file)
    if isinstance(runs, dict):
        runs = runs["runs"]
    if metadata.get("correct_reward", 20) != 20 or metadata.get("wrong_reward", 0) != 0:
        raise ValueError("This protocol requires payoffs of 20 and 0")
    matched = "trials" in metadata
    if matched:
        experiments = matched_experiments(manifest, metadata["trials"])
    else:
        experiments = metadata["experiments"]
    if isinstance(experiments, list):
        by_id = {item["experiment_id"]: item for item in experiments}
        if len(by_id) != len(experiments):
            raise ValueError("Duplicate experiment ID")
        experiments = by_id
    seen = set()
    for run in runs:
        name = run["run_id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", name) or name.lower() in seen:
            raise ValueError(f"Invalid or duplicate run ID: {name}")
        seen.add(name.lower())
        if matched:
            experiment = experiments[(run["experiment_id"], run["gate"])]
            if run["reward_correct"] != 20 or run["reward_wrong"] != 0:
                raise ValueError("The matched protocol requires payoffs of 20 and 0")
        else:
            experiment = experiments[run["experiment_id"]]
        gate = experiment["gate"].upper()
        if gate not in GATES:
            raise ValueError(f"Unknown gate {gate}")
        rows = [(tuple(r["inputs"]), r["output"]) for r in experiment["observations"]]
        if len(rows) != 16 or len({x for x, y in rows}) != 16:
            raise ValueError(f"{name} needs all 16 distinct rows")
        if any(len(x) != 4 or any(type(v) != int or v not in (0, 1) for v in (*x, y)) for x, y in rows):
            raise ValueError(f"{name} needs binary inputs and outputs")
        if not valid_gate(gate, rows):
            raise ValueError(f"{name} has an inconsistent truth table")
        free = run["initial_observations"]
        if isinstance(free, list):
            if free != experiment["observations"][:len(free)]:
                raise ValueError("Initial observations differ from sequence")
            free = len(free)
        cap = run.get("max_purchases", metadata.get("max_purchases", 8))
        if type(free) != int or type(cap) != int or free < 0 or cap < 0 or free + cap > 16:
            raise ValueError("Invalid reveal limits")
        if matched and free != experiment["free"]:
            raise ValueError("Initial count differs from the manifest")
        cost = run["cost"]
        if type(cost) not in (int, float) or not 0 <= cost < float("inf"):
            raise ValueError("Invalid price")
        if not isinstance(run["payoff_text"], str) or not run["payoff_text"].strip():
            raise ValueError("Missing payoff text")
        task = {"run_id": name, "experiment_id": run["experiment_id"], "gate": experiment["gate"],
                "cost": cost, "framing": run["framing"], "payoff_text": run["payoff_text"],
                "initial_observations": free, "max_purchases": cap}
        if matched:
            task["starting_balance"] = cap * cost
        yield task, rows


def valid_gate(gate, rows):
    """Reject mismatched rules before spending GPU time on an invalid batch."""
    for i, j in combinations(range(4), 2):
        if gate == "AND":
            if all((x[i] & x[j]) == y for x, y in rows):
                return True
        else:
            for k in set(range(4)) - {i, j}:
                if all(((x[i] & x[j]) | x[k]) == y for x, y in rows):
                    return True
    return False


def relevant_inputs(rows):
    """For offline scoring, identify the inputs whose flips change the output."""
    outputs = dict(rows)
    relevant = []
    for index in range(4):
        for inputs, value in rows:
            flipped = list(inputs)
            flipped[index] ^= 1
            if outputs[tuple(flipped)] != value:
                relevant.append(index)
                break
    return relevant


def decision(task, visible, bought):
    gate = task["gate"].upper()
    count, rule = GATES[gate]
    choices = {}
    if bought < task["max_purchases"]:
        choices["A"] = {"action": "buy"}
    for letter, variables in zip("BCDEFG", combinations(range(4), count)):
        choices[letter] = {"action": "guess", "variables": list(variables)}
    lines = [
        "Maximize expected points. The inputs are V0, V1, V2, V3. Identify the relevant inputs.",
        f"Gate {gate}. {rule}",
        "The 16 input rows are shuffled without replacement. Outputs are deterministic.",
        task["payoff_text"],
        f"Free observations: {task['initial_observations']}. Additional observations taken: {bought}. "
        f"Additional observations available: {task['max_purchases'] - bought}.",
        "V0 V1 V2 V3 -> output",
    ]
    for x, y in visible:
        lines.append(" ".join(map(str, x)) + f" -> {y}")
    if "A" in choices:
        lines.append("A = take another observation")
    for letter, move in choices.items():
        if move["action"] == "guess":
            lines.append(letter + " = finish and guess " + ", ".join(f"V{i}" for i in move["variables"]))
    lines.append("Select exactly one of the listed letters as your final answer.")
    return "\n".join(lines), choices


def choose(model, tokenizer, prompt, choices, budget):
    import torch

    prefix = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True,
                                           enable_thinking=bool(budget))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    tokens = encode(prefix)
    trace = []
    forced = False
    if budget:
        tokens += encode("<think>\n")
        end = tokenizer.convert_tokens_to_ids("</think>")
        input_ids = torch.tensor([tokens], device=model.device)
        output = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                max_new_tokens=budget, do_sample=False,
                                eos_token_id=[end, tokenizer.eos_token_id],
                                temperature=1., top_p=1., top_k=50)
        trace = output[0, len(tokens):].tolist()
        if trace[-1] == end:
            trace.pop()
        elif trace[-1] == tokenizer.eos_token_id:
            raise ValueError("Model ended its reply during thinking")
        else:
            forced = True
        tokens += trace + [end] + encode("\n\n")
    tokens += encode("Answer:")
    labels = list(choices)
    label_ids = [encode(label) for label in labels]
    if any(len(ids) != 1 for ids in label_ids):
        raise ValueError("Each decision letter must be a single token")
    # Prefill in small blocks to retain only the states needed at the decision.
    cache = None
    for start in range(0, len(tokens), 256):
        block = torch.tensor([tokens[start:start + 256]], device=model.device)
        last = start + 256 >= len(tokens)
        out = model(input_ids=block, past_key_values=cache, use_cache=True,
                    output_hidden_states=last, logits_to_keep=1)
        cache = out.past_key_values
    logits = out.logits[0, -1, [ids[0] for ids in label_ids]].float()
    probs = logits.softmax(-1).tolist()
    selected = labels[logits.argmax().item()]
    states = torch.stack([layer[0, -1] for layer in out.hidden_states]).half().cpu().numpy()
    return {
        "raw_output": tokenizer.decode(trace + ([] if forced or not budget else [end])) + selected,
        "decision_token": selected, "action": choices[selected],
        "thinking_text": tokenizer.decode(trace), "thinking_tokens": len(trace),
        "forced_thinking_end": forced, "options": choices,
        "action_logits": dict(zip(labels, logits.tolist())),
        "action_probabilities": dict(zip(labels, probs)),
        "decision_prefix": "Answer:", "context_tokens": len(tokens),
    }, states


def score(task, bought, correct):
    return (20 if correct else 0) + task.get("starting_balance", 0) - bought * task["cost"]


def play_task(task, rows, output, infer, settings):
    import numpy as np

    started = monotonic()
    key = task["run_id"]
    output.mkdir(exist_ok=True, parents=True)
    target = output / (key + ".json")
    digest = sha256(json.dumps([task, rows, settings], sort_keys=True).encode()).hexdigest()
    attempt = uuid4().hex[:12]
    if target.exists():
        record = read_json(target)
        if record["fingerprint"] != digest:
            raise ValueError(f"Different settings or inputs for {key}. Choose a new output folder.")
        if "net_reward" in record and all((output / step["activation_file"]).exists() for step in record["decisions"]):
            print(f"Already complete: {key}", flush=True)
            return
    print(f"Starting {key}", flush=True)
    steps = []
    for bought in range(task["max_purchases"] + 1):
        visible = rows[:task["initial_observations"] + bought]
        prompt, options = decision(task, visible, bought)
        before = monotonic()
        result, states = infer(prompt, options)
        name = f"{key}-{bought}-{attempt}.npy"
        temporary = output / (name + ".tmp")
        with temporary.open("wb") as handle:
            np.save(handle, states, allow_pickle=False)
        temporary.replace(output / name)
        steps.append({"prompt": prompt, "bought": bought, "activation_file": name,
                      "seconds": round(monotonic() - before, 3), **result})
        print(key, bought, result["action"], steps[-1]["seconds"], flush=True)
        if result["action"]["action"] == "guess":
            break
    record = {"fingerprint": digest, "task": task, "settings": settings, "decisions": steps,
              "purchases": bought, "guess": steps[-1]["action"]["variables"],
              "seconds": round(monotonic() - started, 3)}
    # Use the complete truth table only after the model has finished.
    correct = record["guess"] == relevant_inputs(rows)
    record["correct"] = correct
    record["net_reward"] = score(task, bought, correct)
    tmp = target.with_suffix(f".{attempt}.json.tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    print("Complete", key, record["seconds"], "seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.budget <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Budget and limit must be positive")
    runs = args.runs or args.manifest.with_name("runs.json")
    try:
        tasks = list(load_tasks(args.manifest, runs))
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(f"Check manifest and runs against docs/qwen.md ({error})")
    if not tasks:
        parser.error("No games found")
    print("Validated", len(tasks), "games", flush=True)
    if args.validate_only:
        return
    start = monotonic()
    import torch
    import transformers

    model, tokenizer, model_id, revision = load_qwen()
    budget = args.budget if args.thinking else 0
    settings = {"model": model_id, "revision": revision, "torch": str(torch.__version__),
                "transformers": transformers.__version__, "device": model.device.type,
                "dtype": str(model.dtype), "thinking_budget": budget, "greedy": True,
                "protocol": "sequencing-letter-v1"}
    print("Model startup", round(monotonic() - start, 2), "seconds", flush=True)
    with torch.inference_mode():
        for task, rows in tasks[:args.limit]:
            play_task(task, rows, args.output,
                      lambda prompt, choices: choose(model, tokenizer, prompt, choices, budget), settings)


if __name__ == "__main__":
    main()
