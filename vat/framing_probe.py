"""Measure Qwen's probability of buying at the first decision under different payoff wordings.

Each prompt shows one item's free row in Boyuan's letter format and asks for one
letter. The model's probability of each letter is read at the answer token from
Ollama's log-probabilities, which are computed before temperature is applied, so
P(buy) equals the choice probability at temperature 1 without sampling. Only the
free row is shown; answers and later rows never enter a prompt.

Review the prompts first, then run (about 30-60 minutes for the full split):
    python3 -m vat.framing_probe --dry-run
    python3 -m vat.framing_probe
Results go to data/qwen3-4b/<split>/framing-probe/results.csv and resume if stopped.
"""
import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path

from . import run_local as local

GATE_LINES = {
    "and": "Gate AND. Output = X AND Y, where X and Y are two distinct inputs. "
           "Each of the six unordered pairs is equally likely.",
    "and_or": "Gate AND_OR. Output = (X AND Y) OR Z, with three distinct inputs. Each of the four sets is "
              "equally likely. Within a set, each input is equally likely to be Z. Guess the set only.",
}
LETTERS = "ABCDEFG"
FIELDS = ["experiment_id", "gate", "price", "cell", "paraphrase", "order", "buy_letter", "p_buy",
          "legal_mass", "top_letter", "wording", "letter_probs"]


def options(gate, order):
    """Letter-labelled actions with buying first or last."""
    guesses = [("guess", s) for s in combinations(range(4), 2 if gate == "and" else 3)]
    actions = [("buy", None)] + guesses if order == "first" else guesses + [("buy", None)]
    return list(zip(LETTERS, actions))


def prompt(gate, row, output, payoff, cap, reward_correct, reward_wrong, order):
    lines = [f"{letter} = take another observation" if kind == "buy"
             else f"{letter} = finish and guess " + ", ".join(f"V{i}" for i in s)
             for letter, (kind, s) in options(gate, order)]
    return "\n".join([
        "Maximize expected points. The inputs are V0, V1, V2, V3. Identify the relevant inputs.",
        GATE_LINES[gate],
        "The 16 input rows are shuffled without replacement. Outputs are deterministic.",
        f"{payoff} Correct answer reward: {reward_correct}. Wrong answer reward: {reward_wrong}.",
        f"Free observations: 1. Additional observations taken: 0. Additional observations available: {cap}.",
        "V0 V1 V2 V3 -> output",
        " ".join(map(str, row)) + f" -> {output}",
        *lines,
        "Select exactly one of the listed letters as your final answer.",
    ])


def letter_probs(text, settings):
    """Probability of each option letter at the token after 'Answer:', renormalized over the letters."""
    reply = local.request("chat", dict(
        model=settings["model"], think=False, stream=False, logprobs=True, top_logprobs=20,
        options=settings["options"],
        messages=[{"role": "user", "content": text}, {"role": "assistant", "content": "Answer:"}]))
    top = reply["logprobs"][0]["top_logprobs"]
    mass = {}
    for t in top:
        token = t["token"].strip()
        if len(token) == 1 and token in LETTERS:
            mass[token] = mass.get(token, 0.0) + math.exp(t["logprob"])
    return mass


def jobs(bank, wordings, prices, orders):
    """Yield one prompt per item, price, wording, paraphrase and letter order."""
    trials = json.loads((bank / "manifest.json").read_text())["trials"]
    outputs = {(t["experiment_id"], t["gate"]): t["outputs"]
               for t in json.loads((bank / "answer_key.json").read_text())["trials"]}
    runs = json.loads((bank / "runs.json").read_text())["runs"]
    cap = runs[0]["max_purchases"]
    reward_correct, reward_wrong = runs[0]["reward_correct"], runs[0]["reward_wrong"]
    if runs[0]["initial_observations"] != 1:
        raise ValueError("The probe assumes one free observation")
    for trial in trials:
        pair = trial["experiment_id"], trial["gate"]
        # Only the free row and its output are shown.
        row, output = trial["experiment"][0], outputs[pair][0]
        for price in prices:
            for cell, texts in wordings.items():
                for k, template in enumerate(texts):
                    payoff = template.format(c=price, total=cap * price)
                    for order in orders:
                        yield dict(experiment_id=pair[0], gate=pair[1], price=price, cell=cell, paraphrase=k,
                                   order=order, wording=payoff,
                                   prompt=prompt(pair[1], row, output, payoff, cap, reward_correct,
                                                 reward_wrong, order))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["pilot", "full"], default="full")
    parser.add_argument("--wordings", type=Path, default=local.ROOT / "configs" / "framing_wordings.json")
    parser.add_argument("--prices", type=int, nargs="+", default=[2, 10])
    parser.add_argument("--orders", nargs="+", choices=["first", "last"], default=["first", "last"],
                        help="Put the buy option first (A) and/or last")
    parser.add_argument("--output", type=Path, help="Default data/qwen3-4b/<split>/framing-probe")
    parser.add_argument("--dry-run", action="store_true", help="Print example prompts and the job count only")
    args = parser.parse_args()
    bank = local.ROOT / "generated" / args.split
    if not (bank / "runs.json").exists():
        parser.error("Generate the bank with python3 -m vat.dataset --config configs/dataset.json --output generated")
    wordings = {k: v for k, v in json.loads(args.wordings.read_text()).items() if not k.startswith("_")}
    all_jobs = list(jobs(bank, wordings, args.prices, args.orders))
    if args.dry_run:
        seen = set()
        for job in all_jobs:
            key = (job["gate"], job["cell"], job["order"])
            if job["paraphrase"] == 0 and job["price"] == args.prices[-1] and key not in seen and job["gate"] == "and":
                seen.add(key)
                print(f"===== {job['cell']} · buy {job['order']} · price {job['price']}\n{job['prompt']}\nAnswer:\n")
        print(f"{len(all_jobs)} prompts in total")
        return

    out = args.output or local.ROOT / "data" / "qwen3-4b" / args.split / "framing-probe"
    out.mkdir(parents=True, exist_ok=True)
    models = {m["name"]: m["digest"] for m in local.request("tags")["models"]}
    if local.MODEL not in models:
        parser.error(f"Install the model with ollama pull {local.MODEL}")
    settings = dict(model=local.MODEL, digest=models[local.MODEL], ollama=local.request("version")["version"],
                    gpu=local.gpu(), split=args.split, prices=args.prices, orders=args.orders, think=False,
                    options=dict(seed=42, temperature=0, num_ctx=4096, num_predict=1),
                    wordings_sha256=sha256(args.wordings.read_bytes()).hexdigest(),
                    runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    meta = out / "settings.json"
    if meta.exists() and json.loads(meta.read_text()) != settings:
        raise SystemExit("Settings, wordings or code changed. Use a fresh --output folder.")
    local.save(meta, settings)
    results = out / "results.csv"
    key = lambda r: (r["experiment_id"], r["gate"], int(r["price"]), r["cell"], int(r["paraphrase"]), r["order"])
    done = {key(r) for r in csv.DictReader(results.open())} if results.exists() else set()
    pending = [j for j in all_jobs if key(j) not in done]
    print(f"{len(done)} done, {len(pending)} to measure. Saving to {results}", flush=True)
    with results.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        if not done:
            writer.writeheader()
        for n, job in enumerate(pending, 1):
            mass = letter_probs(job["prompt"], settings)
            labels = dict(options(job["gate"], job["order"]))
            legal = {letter: mass.get(letter, 0.0) for letter in labels}
            total = sum(legal.values())
            buy_letter = next(letter for letter, (kind, _) in labels.items() if kind == "buy")
            writer.writerow(dict(
                {k: job[k] for k in ("experiment_id", "gate", "price", "cell", "paraphrase", "order", "wording")},
                buy_letter=buy_letter, p_buy=legal[buy_letter] / total if total else float("nan"),
                legal_mass=total, top_letter=max(legal, key=legal.get),
                letter_probs=json.dumps({k: round(v / total, 6) for k, v in legal.items()} if total else {})))
            if n % 200 == 0 or n == len(pending):
                stream.flush()
                print(f"{n}/{len(pending)}", flush=True)


if __name__ == "__main__":
    main()
