"""Offline, noiseless two-gate VAT trial preparation and oracle."""
import argparse
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import random


@dataclass
class Config:
    seed: str = "vat-lead-001"
    trials_per_gate: int = 100
    costs: list = field(default_factory=lambda: [0, 2, 10])
    reward_correct: float = 20
    reward_wrong: float = 0
    initial_observations: int = 1
    max_purchases: int = 8
    prompts: dict = field(default_factory=lambda: {
        "gain": "You earn {cost} points for each observation you do not take, out of {M} available purchases. Correct answers earn {reward_correct} points and wrong answers earn {reward_wrong} points.",
        "loss": "You start with {M_cost} points and lose {cost} points for each observation you take. Correct answers earn {reward_correct} points and wrong answers earn {reward_wrong} points.",
        "neutral": "Observations cost 0 points. Correct answers earn {reward_correct} points and wrong answers earn {reward_wrong} points.",
    })

    def validate(self):
        if not isinstance(self.seed, str) or not self.seed:
            raise ValueError("seed must be a nonempty string")
        for name, low, high in (("trials_per_gate", 1, 100000), ("initial_observations", 0, 16),
                               ("max_purchases", 0, 16)):
            v = getattr(self, name)
            if type(v) is not int or not low <= v <= high:
                raise ValueError(f"Invalid {name}")
        if self.initial_observations + self.max_purchases > 16:
            raise ValueError("Initial observations plus purchases cannot exceed 16 distinct inputs")
        if not self.costs or 0 not in self.costs or len(set(self.costs)) != len(self.costs):
            raise ValueError("costs must be distinct and include zero")
        for value in [*self.costs, self.reward_correct, self.reward_wrong]:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Costs and rewards must be finite numbers")
        if min(self.costs) < 0 or self.reward_correct <= self.reward_wrong:
            raise ValueError("Costs must be nonnegative and correct reward must exceed wrong reward")
        if set(self.prompts) != {"gain", "loss", "neutral"}:
            raise ValueError("Provide gain, loss and neutral templates")
        for framing in self.prompts:
            self.prompt(framing, 2)
        return self

    def prompt(self, framing, cost):
        return self.prompts[framing].format(cost=cost, M=self.max_purchases,
                                            M_cost=self.max_purchases * cost,
                                            reward_correct=self.reward_correct, reward_wrong=self.reward_wrong)


def rng(seed, key):
    return random.Random(int.from_bytes(sha256(f"vat-two-gate-v1:{seed}:{key}".encode()).digest(), "big"))


def hypotheses(gate):
    """An and_or function is (AND operand, AND operand, OR operand)."""
    if gate == "and":
        return list(combinations(range(4), 2))
    if gate == "and_or":
        return [(a, b, z) for a, b in combinations(range(4), 2) for z in range(4) if z not in (a, b)]
    raise ValueError("Unknown gate")


def answer(h):
    return tuple(sorted(h))


def output(gate, h, x):
    if gate == "and":
        return int(x[h[0]] and x[h[1]])
    return int((x[h[0]] and x[h[1]]) or x[h[2]])


def consistent(gate, hs, observations):
    return tuple(h for h in hs if all(output(gate, h, x) == y for x, y in observations))


def entropy(counts):
    n = sum(counts.values())
    return -sum((v/n) * math.log2(v/n) for v in counts.values() if v)


def answer_counts(hs):
    counts = {}
    for h in hs:
        a = answer(h)
        counts[a] = counts.get(a, 0) + 1
    return counts


def oracle(gate, hs, future, cost, correct, wrong):
    """Return the full reachable decision tree in unframed net-payoff units.

    The uniform prior is over underlying functions. Guess values aggregate
    functions with the same relevant-variable set. Ties favor stopping.
    """
    nodes = []

    def solve(current, k, path):
        counts = answer_counts(current)
        best_count = max(counts.values())
        best_answer = min(a for a, n in counts.items() if n == best_count)
        p = best_count / len(current)
        stop = p * correct + (1-p) * wrong
        node = {"step": k, "outcome_prefix": list(path), "eu_stop": stop,
                "eu_observe": None, "eig_bits": None, "optimal_action": {"action": "guess", "variables": list(best_answer)}}
        nodes.append(node)
        if k == len(future):
            node["expected_purchases"] = 0.0
            return stop, 0.0
        branches = []
        for y in (0, 1):
            child = tuple(h for h in current if output(gate, h, future[k]) == y)
            if child:
                value, purchases = solve(child, k+1, (*path, y))
                branches.append((len(child)/len(current), child, value, purchases))
        observe = -cost + sum(p * v for p, _, v, _ in branches)
        node["eu_observe"] = observe
        node["eig_bits"] = max(0.0, entropy(counts) - sum(p * entropy(answer_counts(child)) for p, child, _, _ in branches))
        if observe > stop + 1e-10:
            node["optimal_action"] = {"action": "observe"}
            purchases = 1 + sum(p * n for p, _, _, n in branches)
            node["expected_purchases"] = purchases
            return observe, purchases
        node["expected_purchases"] = 0.0
        return stop, 0.0

    solve(tuple(hs), 0, ())
    return nodes


def sample_trials(c, gate):
    catalog = hypotheses(gate)
    inputs = list(product((0, 1), repeat=4))
    trials, rejected, attempt = [], 0, 0
    while len(trials) < c.trials_per_gate:
        if attempt >= max(10000, c.trials_per_gate * 1000):
            raise ValueError(f"Cannot sample enough unresolved {gate} trials; reduce initial_observations")
        stream = rng(c.seed, f"{gate}:candidate:{attempt}")
        attempt += 1
        h = stream.choice(catalog)
        order = inputs.copy()
        stream.shuffle(order)
        past = [(x, output(gate, h, x)) for x in order[:c.initial_observations]]
        remaining = consistent(gate, catalog, past)
        if len(answer_counts(remaining)) <= 1:
            rejected += 1
            continue
        future = order[c.initial_observations:c.initial_observations+c.max_purchases]
        tid = f"{gate}-{len(trials):03d}"
        public = {"id": tid, "gate": gate, "initial": [
            {"inputs": list(x), "output": y} for x, y in past], "future_inputs": [list(x) for x in future]}
        private = {"id": tid, "function": list(h), "answer": list(answer(h)),
                   "future_outputs": [output(gate, h, x) for x in future]}
        trials.append((public, private, remaining))
    return trials, rejected


def generate(c):
    c.validate()
    manifest, keys, schedule, oracle_records, table, rejected = [], [], [], [], [], {}
    for gate in ("and", "and_or"):
        trials, rejected[gate] = sample_trials(c, gate)
        for cost in c.costs:
            expected, realized = [], []
            for public, private, remaining in trials:
                nodes = oracle(gate, remaining, public["future_inputs"], cost, c.reward_correct, c.reward_wrong)
                expected.append(nodes[0]["expected_purchases"])
                by_path = {tuple(n["outcome_prefix"]): n for n in nodes}
                path, decisions = (), []
                while True:
                    node = by_path[path]
                    decisions.append(list(path))
                    if node["optimal_action"]["action"] != "observe":
                        break
                    path = (*path, private["future_outputs"][len(path)])
                oracle_records.append({"trial_id": public["id"], "cost": cost, "nodes": nodes,
                                       "realized_optimal_path": decisions})
                realized.append(len(decisions) - 1)
            table.append({"gate": gate, "cost": cost, "mean_optimal_purchases": sum(expected)/len(expected),
                          "mean_realized_optimal_purchases": sum(realized)/len(realized)})
        for public, private, _ in trials:
            manifest.append(public)
            keys.append(private)
            for cost in c.costs:
                for framing in (("neutral",) if cost == 0 else ("gain", "loss")):
                    identity = [c.seed, public["id"], cost, framing, c.reward_correct, c.reward_wrong,
                                c.initial_observations, c.max_purchases]
                    rid = sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
                    schedule.append({"run_id": rid, "trial_id": public["id"], "gate": gate,
                                     "cost": cost, "framing": framing, "prompt": c.prompt(framing, cost)})
    rng(c.seed, "schedule").shuffle(schedule)
    catalog = {g: [{"function": list(h), "answer": list(answer(h))} for h in hypotheses(g)]
               for g in ("and", "and_or")}
    return {"manifest": manifest, "answer_key": {"catalog": catalog, "trials": keys},
            "schedule": schedule, "oracle_private": oracle_records,
            "summary": {"schema_version": 3, "config": asdict(c), "rejected_resolved": rejected,
                        "mean_optimal_purchases": table, "prior": "uniform underlying functions",
                        "oracle_units": "net reward excluding framing endowment and sunk costs"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        c = Config(**json.loads(args.config.read_text(encoding="utf-8")))
        artifacts = generate(c)
    except (TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in artifacts.items():
        (args.output / f"{name}.json").write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {len(artifacts['manifest'])} trials and {len(artifacts['schedule'])} runs to {args.output}")


if __name__ == "__main__":
    main()
