"""Bayesian state of each recorded model decision, computed from visible rows only.

Every quantity here is derived from what the prompt shows: the gate, the
revealed rows, purchases left and the price. Nothing uses the hidden answer
except `answer_correct`, which is a post-hoc label and never a probe input.
Values reuse `vat/generate-baselines.py` so they match the baselines notebook.
"""
from __future__ import annotations

import importlib.util
import json
import re
from dataclasses import dataclass
from math import log
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUTS = [tuple(int(b) for b in f"{i:04b}") for i in range(16)]
ROW = re.compile(r"^([01]) ([01]) ([01]) ([01]) -> ([01])$", re.M)
EPS = 1e-10


def _baselines():
    spec = importlib.util.spec_from_file_location("vat_baselines", ROOT / "vat" / "generate-baselines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_B = _baselines()


@dataclass(frozen=True)
class _Config:
    reward_correct: float = 20
    reward_wrong: float = 0


_PLANNERS: dict[tuple, object] = {}


def planner(gate: str, cost: float):
    key = (gate, float(cost))
    if key not in _PLANNERS:
        _PLANNERS[key] = _B.Planner(gate, _Config(), costs=(float(cost),))
    return _PLANNERS[key]


def visible_rows(prompt: str) -> list[tuple[tuple[int, ...], int]]:
    return [(tuple(int(v) for v in m[:4]), int(m[4])) for m in ROW.findall(prompt)]


def bayes_state(gate: str, rows, left: int, cost: float) -> dict:
    """Posterior summary and expected points for stopping, buying once, or planning."""
    p = planner(gate, cost)
    mask = p.full
    for x, y in rows:
        ones = p.masks[x]
        mask &= ones if y else ~ones
    if not mask:
        raise ValueError("Visible rows are inconsistent with the gate")
    counts, conf, entropy, eu_stop = p._belief(mask)
    n = 16 - len(rows)
    branches = p._branches(mask, n) if n else []
    eig = max(0.0, entropy - sum(q * p._belief(m)[2] for m, q in branches))
    can_buy = left > 0 and n > 0
    after = sum(q * p._belief(m)[3] for m, q in branches) if branches else eu_stop
    eu_one_more = after - cost if can_buy else np.nan
    eu_continue = p._continue(mask, n, left)[0] if can_buy else np.nan
    total = mask.bit_count()
    posterior = {a: c / total for a, c in counts.items()}
    return {
        "confidence": conf, "entropy_bits": entropy, "eig_bits": eig,
        "n_answers_left": len(counts), "eu_stop": eu_stop,
        "eu_one_more": eu_one_more, "eu_continue": eu_continue,
        # Net expected points of buying (and then acting optimally) over stopping now.
        "value_of_buying": eu_continue - eu_stop if can_buy else np.nan,
        "myopic_value_of_buying": eu_one_more - eu_stop if can_buy else np.nan,
        "optimal_buy": bool(can_buy and eu_continue > eu_stop + EPS),
        "posterior": posterior,
    }


def letter_decisions(jsonl: Path, split: str) -> pd.DataFrame:
    """One row per decision in Boyuan's letter-choice records, with Bayesian state."""
    out = []
    for line_no, line in enumerate(jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        game = json.loads(line)
        task = game["task"]
        n_dec = len(game["decisions"])
        for i, d in enumerate(game["decisions"]):
            rows = visible_rows(d["prompt"])
            left = task["max_purchases"] - d["bought"]
            s = bayes_state(task["gate"], rows, left, task["cost"])
            probs = d["action_probabilities"]
            logits = d["action_logits"]
            guess_letters = [k for k, v in d["options"].items() if v["action"] == "guess"]
            guess_lse = np.logaddexp.reduce([logits[k] for k in guess_letters])
            action = d["action"]["action"]
            chosen = tuple(d["action"].get("variables", ()))
            seen_rows = {x: y for x, y in rows}
            identity = {f"row{i}_seen": int(x in seen_rows) for i, x in enumerate(INPUTS)}
            identity.update({f"row{i}_out": seen_rows.get(x, 0) for i, x in enumerate(INPUTS)})
            out.append({**identity,
                "split": split, "line": line_no, "decision": i, "is_last": i == n_dec - 1,
                "activation_file": d["activation_file"], "run_id": task["run_id"],
                "experiment_id": task["experiment_id"], "gate": task["gate"],
                "cost": task["cost"], "framing": task["framing"],
                "condition": f"{task['gate']}|{task['framing']}|{task['cost']:g}",
                "is_loss": task["framing"] == "loss",
                "seen": len(rows), "bought": d["bought"], "left": left,
                "n_output_ones": sum(y for _, y in rows),
                "action": action, "buy": action == "buy",
                "p_buy": probs.get("A", np.nan),
                # Log-odds of buying versus any guess, from the legal-letter logits.
                "buy_logodds": (logits["A"] - guess_lse) if "A" in logits else np.nan,
                "choice_entropy": -sum(v * log(v) for v in probs.values() if v > 0),
                "chosen_posterior": s["posterior"].get(chosen, 0.0) if action == "guess" else np.nan,
                "answer_correct": bool(game["correct"]) if action == "guess" else np.nan,
                **{k: v for k, v in s.items() if k != "posterior"},
            })
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = letter_decisions(ROOT / "results/qwen3-4b/full.jsonl", "full")
    print(df.shape)
    print(df.groupby(["gate", "framing", "cost"])[["buy", "optimal_buy", "confidence", "value_of_buying"]].mean().round(2))
