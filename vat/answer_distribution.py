"""Measure a Qwen batch's probability distribution over answer sets at each final guess.

For every scored game, the final prompt (and, in thinking mode, the recorded
reasoning) is replayed with the answer prefilled one switch at a time. The
next-token log-probabilities give the model's probability of each legal next
switch in ascending order. Renormalizing over legal switches at each step gives
the distribution that the structured-output constraint enforces, conditional on
guessing. The evidence-based posterior is computed from the revealed rows.

Usage (Ollama running, same model digest as the batch):
    python3 -m vat.answer_distribution data/qwen3-4b/full/direct data/qwen3-4b/pilot/all16-think
Results are appended to <batch>/answer_distribution.csv, skipping finished games.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from . import run_local as local
from .dataset import answer, circuit, hs

FIELDS = ["run_id", "experiment_id", "gate", "cost", "framing", "encoding", "think", "forced", "guess",
          "correct", "model_top", "model_max_prob", "model_entropy_bits", "model_probs", "legal_mass_min",
          "posterior_of_model_top", "posterior_of_guess", "posterior_max", "posterior_entropy_bits"]


def posterior(gate, rows):
    """Uniform prior over circuits consistent with the rows, summed by answer set."""
    alive = [h for h in hs(gate) if all(circuit(gate, h, x) == y for x, y in rows)]
    counts = Counter(answer(gate, h) for h in alive)
    return {a: c / len(alive) for a, c in counts.items()}


def entropy(probs):
    return -sum(p * math.log2(p) for p in probs if p > 0)


def distribution(messages, settings, size, encoding):
    """Probability of every ascending answer set, by prefilling one switch at a time."""
    labels = local.labels(encoding)
    digits = encoding == "digits"
    results, legal = {}, []

    def expand(chosen, weight):
        if len(chosen) == size:
            results[tuple(chosen)] = weight
            return
        start = chosen[-1] + 1 if chosen else 0
        candidates = range(start, len(labels) - (size - len(chosen) - 1))
        # Digits are separate tokens after a space; sentence names carry their own leading space.
        prefill = local.FORCE_PREFIX + "guess" + "".join(" " + labels[i] for i in chosen) + (" " if digits else "")
        reply = local.request("chat", dict(
            model=settings["model"], think=settings["think"], stream=False, logprobs=True, top_logprobs=20,
            options=dict(settings["options"], num_predict=1),
            messages=messages[:-1] + [dict(messages[-1], content=prefill)]))
        top = reply["logprobs"][0]["top_logprobs"]
        mass = {i: sum(math.exp(t["logprob"]) for t in top if t["token"].strip() == labels[i]) for i in candidates}
        total = sum(mass.values())
        legal.append(total)
        for i, p in mass.items():
            if total > 0:
                expand(chosen + [i], weight * p / total)

    expand([], 1.0)
    return results, min(legal)


def measure(batch):
    """Append one row per scored game that is not yet in answer_distribution.csv."""
    settings = json.loads((batch / "settings.json").read_text())
    models = {m["name"]: m["digest"] for m in local.request("tags")["models"]}
    if models.get(settings["model"]) != settings["digest"]:
        raise SystemExit(f"{batch}: installed {settings['model']} differs from the batch's model digest")
    bank = local.ROOT / "generated" / settings["split"]
    index = lambda name: {(t["experiment_id"], t["gate"]): t
                          for t in json.loads((bank / f"{name}.json").read_text())["trials"]}
    trials, keys = index("manifest"), index("answer_key")
    encoding = settings.get("encoding", "digits")
    out = batch / "answer_distribution.csv"
    done = {r["run_id"] for r in csv.DictReader(out.open())} if out.exists() else set()
    records = [json.loads(p.read_text()) for p in sorted((batch / "runs").glob("*.json"))]
    pending = [r for r in records if "result" in r and r["result"]["run_id"] not in done]
    print(f"{batch}: {len(done)} done, {len(pending)} to measure", flush=True)
    with out.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        if not done:
            writer.writeheader()
        for n, record in enumerate(pending, 1):
            result, final = record["result"], record["decisions"][-1]
            pair = result["experiment_id"], result["gate"]
            messages = [{"role": "user", "content": final["prompt"]}, {"role": "assistant"}]
            if settings["think"]:
                attempts = json.loads((batch / "reasoning" / f"{result['run_id']}.json").read_text())["attempts"]
                thinking = attempts[final["attempt"]]["thinking"]
                messages[-1]["thinking"] = thinking + (local.FORCE_NOTE if final.get("forced") else "")
            size = 2 if result["gate"] == "and" else 3
            probs, legal = distribution(messages, settings, size, encoding)
            seen = result["observations"]
            post = posterior(result["gate"], list(zip(map(tuple, trials[pair]["experiment"][:seen]),
                                                      keys[pair]["outputs"][:seen])))
            top = max(probs, key=probs.get)
            writer.writerow(dict(
                run_id=result["run_id"], experiment_id=pair[0], gate=pair[1], cost=result["cost"],
                framing=result["framing"], encoding=encoding, think=settings["think"],
                forced=bool(final.get("forced")), guess=" ".join(map(str, result["guess"])),
                correct=result["correct"], model_top=" ".join(map(str, top)), model_max_prob=probs[top],
                model_entropy_bits=entropy(probs.values()),
                model_probs=json.dumps({" ".join(map(str, a)): round(p, 6) for a, p in probs.items()}),
                legal_mass_min=legal, posterior_of_model_top=post.get(top, 0.0),
                posterior_of_guess=post.get(tuple(result["guess"]), 0.0), posterior_max=max(post.values()),
                posterior_entropy_bits=entropy(post.values())))
            stream.flush()
            if n % 100 == 0 or n == len(pending):
                print(f"{batch.name}: {n}/{len(pending)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", type=Path, nargs="+", help="Batch directories with settings.json and runs/")
    for batch in parser.parse_args().batches:
        measure(batch)


if __name__ == "__main__":
    main()
