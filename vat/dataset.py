"""Generate notebook-format matched two-gate VAT datasets."""
import argparse
from collections import Counter
from dataclasses import dataclass, field, asdict
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import random

from notebooks import vat_sequencing as notebook


@dataclass
class Config:
    variables: int = 4
    full_experiments: int = 100
    pilot_experiments: int = 10
    full_seed: int = 42
    pilot_seed: int = 8675309
    costs: list = field(default_factory=lambda: [0, 2, 10])
    utility_per_bit: float = 1.0
    lambda_mode: str = "fixed"
    reward_correct: float = 20
    reward_wrong: float = 0
    initial_observations: int = 1
    max_purchases: int = 14
    counterbalance_answers: bool = True
    legacy_run_ids: bool = False
    exclude_resolved_at_n0: bool = False
    prompts: dict = field(default_factory=lambda: {
        "gain": "You earn {cost} points for each observation you do not take, with at most {M} observations available after the initial evidence. Correct answer reward: {reward_correct}. Wrong answer reward: {reward_wrong}.",
        "loss": "You start with {M_cost} points and lose {cost} points for each observation you take, with at most {M} observations available after the initial evidence. Correct answer reward: {reward_correct}. Wrong answer reward: {reward_wrong}.",
        "neutral": "Observations cost zero points, with at most {M} observations available after the initial evidence. Correct answer reward: {reward_correct}. Wrong answer reward: {reward_wrong}.",
    })

    def validate(self):
        if type(self.legacy_run_ids) is not bool:
            raise ValueError("legacy_run_ids must be boolean")
        if self.legacy_run_ids and (self.counterbalance_answers or self.max_purchases != 8
                                    or self.initial_observations != 1):
            raise ValueError("Legacy run IDs belong to the original 8-purchase letter bank")
        if type(self.counterbalance_answers) is not bool:
            raise ValueError("counterbalance_answers must be boolean")
        if self.variables != 4:
            raise ValueError("The current two-gate design uses exactly four variables")
        for name in ("full_experiments", "pilot_experiments", "initial_observations", "max_purchases"):
            value = getattr(self, name)
            limit = 16 if name in ("initial_observations", "max_purchases") else 100000
            if type(value) is not int or not 0 <= value <= limit:
                raise ValueError(f"Invalid {name}")
        if self.initial_observations + self.max_purchases > 16:
            raise ValueError("Initial observations plus purchases cannot exceed 16")
        if self.full_experiments < 1 or not self.costs or 0 not in self.costs or len(set(self.costs)) != len(self.costs):
            raise ValueError("Need full experiments and distinct costs including zero")
        if not all(math.isfinite(float(x)) for x in [*self.costs, self.utility_per_bit,
                                                      self.reward_correct, self.reward_wrong]):
            raise ValueError("Costs, lambda and rewards must be finite")
        if any(x < 0 for x in self.costs):
            raise ValueError("Costs must be nonnegative")
        if self.lambda_mode not in ("fixed", "scaled"):
            raise ValueError("lambda_mode must be fixed or scaled")
        if set(self.prompts) != {"gain", "loss", "neutral"}:
            raise ValueError("Prompt config needs gain, loss and neutral templates")
        return self

    def prompt(self, framing, cost):
        return self.prompts[framing].format(cost=cost, M=self.max_purchases,
            M_cost=self.max_purchases * cost, reward_correct=self.reward_correct,
            reward_wrong=self.reward_wrong)


def hs(gate):
    if gate == "and":
        return list(combinations(range(4), 2))
    if gate == "and_or":
        return [(a, b, z) for a, b in combinations(range(4), 2) for z in range(4) if z not in (a, b)]
    raise ValueError(gate)


def answer(gate, h):
    return tuple(h) if gate == "and" else tuple(sorted(h))


def circuit(gate, h, x):
    return int(x[h[0]] and x[h[1]]) if gate == "and" else int((x[h[0]] and x[h[1]]) or x[h[2]])


def generalized_analyze(experiment, hypotheses, true_hypothesis, gate):
    """Notebook fields over answers, plus function-level diagnostics."""
    function_beliefs = {tuple(h): 1 / len(hypotheses) for h in hypotheses}
    records = []
    for seen in range(len(experiment) + 1):
        remaining = experiment[seen:]
        beliefs = marginalize(gate, function_beliefs)
        eig_function = (sum(generalized_eig(function_beliefs, x, gate, True) for x in remaining) / len(remaining)
                        if remaining else 0.0)
        eig = (sum(generalized_eig(function_beliefs, x, gate) for x in remaining) / len(remaining)
               if remaining else 0.0)
        row = {"observations_seen": seen, "beliefs": {str(k): v for k, v in beliefs.items()},
               "confidence": max(beliefs.values()), "entropy_bits": notebook.entropy(beliefs),
               "expected_next_gain_bits": eig}
        if gate == "and_or":
            row.update({"beliefs_function": {str(k): v for k, v in function_beliefs.items()},
                        "confidence_function": max(function_beliefs.values()),
                        "entropy_bits_function": notebook.entropy(function_beliefs),
                        "expected_next_gain_bits_function": eig_function})
        records.append(row)
        if seen == len(experiment):
            break
        y = circuit(gate, true_hypothesis, experiment[seen])
        function_beliefs = {h: p if circuit(gate, h, experiment[seen]) == y else 0.0
                            for h, p in function_beliefs.items()}
        total = sum(function_beliefs.values())
        function_beliefs = {h: p / total for h, p in function_beliefs.items()}
    return records


def marginalize(gate, function_beliefs):
    if gate == "and":
        return dict(function_beliefs)
    beliefs = {}
    for hypothesis, probability in function_beliefs.items():
        key = answer(gate, hypothesis)
        beliefs[key] = beliefs.get(key, 0.0) + probability
    return beliefs


def generalized_eig(function_beliefs, inputs, gate, function_level=False):
    beliefs = function_beliefs if function_level else marginalize(gate, function_beliefs)
    current = notebook.entropy(beliefs)
    expected_after = 0.0
    for y in (0, 1):
        weights = {h: p for h, p in function_beliefs.items() if circuit(gate, h, inputs) == y}
        probability = sum(weights.values())
        if probability:
            posterior_function = {h: p / probability for h, p in weights.items()}
            posterior = posterior_function if function_level else marginalize(gate, posterior_function)
            expected_after += probability * notebook.entropy(posterior)
    return current - expected_after


def build_optimal_tree(gate, hypotheses, experiment, observations, cap, reward, wrong, cost):
    rows = []
    def visit(current, index, prefix):
        counts = Counter(answer(gate, h) for h in current)
        p_correct = max(counts.values()) / len(current)
        stop = p_correct * reward + (1-p_correct) * wrong
        row = {"observations_seen": len(observations) + index, "outcome_prefix": list(prefix),
               "eu_stop": stop, "eu_observe": None, "optimal_action": "stop", "expected_purchases": 0.0}
        rows.append(row)
        if index >= cap or len(observations) + index >= len(experiment):
            return stop, 0.0
        x = experiment[len(observations) + index]
        branches = []
        for y in (0, 1):
            child = [h for h in current if circuit(gate, h, x) == y]
            if child:
                child_value, child_purchases = visit(child, index+1, (*prefix, y))
                branches.append((len(child)/len(current), child_value, child_purchases))
        observe = -cost + sum(p * value for p, value, _ in branches)
        row["eu_observe"] = observe
        if observe > stop + 1e-12:
            row["optimal_action"] = "observe"
            row["expected_purchases"] = 1 + sum(p * n for p, _, n in branches)
            return observe, row["expected_purchases"]
        return stop, 0.0
    current = list(hypotheses)
    for x, y in observations:
        current = [h for h in current if circuit(gate, h, x) == y]
    visit(current, 0, ())
    return rows


def circuit_schedule(gate, seed, count, counterbalance=True):
    """Assign circuits independently of input permutations and economic conditions.

    Use complete cycles plus a random relabeling of a balanced remainder.
    Shuffle the entire schedule so trial position reveals no block structure.
    Disabling balance draws circuits independently with a seed per item.
    """
    choices = hs(gate)
    if not counterbalance:
        return [random.Random(int.from_bytes(sha256(
            f"{seed}:{gate}:{i}:answer".encode()).digest(), "big")).choice(choices)
                for i in range(count)]

    rng = random.Random(f"{seed}:{gate}:counterbalance-v1")
    labels = rng.sample(range(4), 4)
    if gate == "and":
        # Consecutive disjoint pairs keep switch frequencies within one.
        cycle = [tuple(sorted((labels[i], labels[j]))) for i, j in
                 [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]]
    else:
        # Each group of four uses each switch once as distractor and once as OR.
        cycle = []
        for shift in (1, 2, 3):
            for i, omitted in enumerate(labels):
                z = labels[(i + shift) % 4]
                a, b = sorted(set(labels) - {omitted, z})
                cycle.append((a, b, z))
    rounds, extra = divmod(count, len(choices))
    schedule = choices * rounds + cycle[:extra]
    rng.shuffle(schedule)
    return schedule


def generate_set(c, label, seed, count):
    """Generate paired input orders, private difficulty diagnostics and priced runs."""
    schedules = {g: circuit_schedule(g, seed, count, c.counterbalance_answers)
                 for g in ("and", "and_or")}
    experiments = notebook.generate_vat(c.variables, count, seed)
    public, private, runs, analyses, oracles = [], [], [], [], []
    resolved_indices = 0
    for ix, seq in enumerate(experiments):
        tid = f"{label}-{ix:03d}"
        prepared = {}
        for gate_name in ("and", "and_or"):
            gate_hypotheses = hs(gate_name)
            hidden_h = schedules[gate_name][ix]
            ys = [circuit(gate_name, hidden_h, x) for x in seq]
            init = list(zip(seq[:c.initial_observations], ys[:c.initial_observations]))
            possible = [h for h in gate_hypotheses if all(circuit(gate_name, h, x) == y for x, y in init)]
            is_resolved = len({answer(gate_name, h) for h in possible}) == 1
            prepared[gate_name] = gate_hypotheses, hidden_h, ys, init, is_resolved
        if any(p[4] for p in prepared.values()):
            resolved_indices += 1
        if c.exclude_resolved_at_n0 and any(p[4] for p in prepared.values()):
            continue
        for gate in ("and", "and_or"):
            hypotheses, hidden, outputs, initial, resolved = prepared[gate]
            public.append({"experiment_id": tid, "gate": gate,
                           "experiment": [list(x) for x in seq],
                           "initial_observations": [{"inputs": list(x), "output": y} for x, y in initial],
                           "resolved_at_n0": resolved})
            # Diagnose the whole sequence once, even for short-budget comparisons.
            base = generalized_analyze(seq, hypotheses, hidden, gate)
            first = next(r["observations_seen"] for r in base
                         if sum(p > 0 for p in r["beliefs"].values()) == 1)
            initial_count = sum(all(circuit(gate, h, x) == y for x, y in initial)
                                for h in hypotheses)
            evidence = ("resolved" if resolved else "uninformative"
                        if initial_count == len(hypotheses) else "partial")
            private.append({"experiment_id": tid, "gate": gate, "hidden_hypothesis": list(hidden),
                            "answer": list(answer(gate, hidden)), "outputs": outputs,
                            "first_solvable_purchases": max(0, first - c.initial_observations),
                            "initial_evidence": evidence})
            for cost in c.costs:
                records = [row.copy() for row in base]
                # Preserve notebook fields and attach the run's myopic EU values.
                answer_count = len({answer(gate, h) for h in hypotheses})
                lambda_scaled = c.reward_correct / math.log2(answer_count)
                lambda_used = c.utility_per_bit if c.lambda_mode == "fixed" else lambda_scaled
                for rec in records:
                    rec["eu_continue"] = notebook.continuation_utility(
                        rec["expected_next_gain_bits"], lambda_used, cost) if rec["observations_seen"] < 16 else None
                    rec["eu_continue_scaled"] = notebook.continuation_utility(
                        rec["expected_next_gain_bits"], lambda_scaled, cost) if rec["observations_seen"] < 16 else None
                    rec["eu_stop"] = 0.0
                    if gate == "and_or":
                        rec["eu_continue_function"] = notebook.continuation_utility(
                            rec["expected_next_gain_bits_function"], lambda_used, cost) if rec["observations_seen"] < 16 else None
                        rec["eu_continue_scaled_function"] = notebook.continuation_utility(
                            rec["expected_next_gain_bits_function"], lambda_scaled, cost) if rec["observations_seen"] < 16 else None
                analyses.append({"experiment_id": tid, "gate": gate, "cost": cost, "records": records})
            for cost in c.costs:
                for framing in (["neutral"] if cost == 0 else ["gain", "loss"]):
                    identity = f"{seed}:{tid}:{gate}:{cost}:{framing}"
                    # The archived letter runs predate the bank-specific ID suffix.
                    if not c.legacy_run_ids:
                        identity += (f":{c.counterbalance_answers}:{count}:"
                                     f"{c.initial_observations}:{c.max_purchases}")
                    run_id = sha256(identity.encode()).hexdigest()
                    runs.append({"run_id": run_id, "experiment_id": tid, "gate": gate,
                                 "cost": cost, "framing": framing,
                                 "initial_observations": c.initial_observations,
                                 "max_purchases": c.max_purchases,
                                 "reward_correct": c.reward_correct, "reward_wrong": c.reward_wrong,
                                 "utility_per_bit": c.utility_per_bit,
                                 "lambda_mode": c.lambda_mode,
                                 "payoff_text": c.prompt(framing, cost)})
                observations = list(zip(seq[:c.initial_observations], outputs[:c.initial_observations]))
                tree = build_optimal_tree(gate, hypotheses, seq, observations, c.max_purchases,
                                          c.reward_correct, c.reward_wrong, cost)
                oracles.append({"experiment_id": tid, "gate": gate, "cost": cost, "nodes": tree})
    purchase_means = []
    for gate_name in ("and", "and_or"):
        for cost in c.costs:
            trees = [x for x in oracles if x["gate"] == gate_name and x["cost"] == cost]
            purchase_means.append({"gate": gate_name, "cost": cost,
                                   "mean_optimal_purchases": sum(x["nodes"][0]["expected_purchases"] for x in trees)/len(trees) if trees else None})
    catalog = {"and": [{"hypothesis": list(h), "answer": list(answer("and", h))} for h in hs("and")],
               "and_or": [{"hypothesis": list(h), "answer": list(answer("and_or", h))} for h in hs("and_or")]}
    return {"manifest": {"trials": public}, "answer_key": {"catalog": catalog, "trials": private},
            "runs": {"runs": runs}, "analysis": {"records": analyses},
            "optimal_oracle": {"records": oracles},
            "metadata": {"seed": seed, "count_per_gate": count, "config": asdict(c),
                         "mean_optimal_purchases": purchase_means,
                         "resolved_at_n0_count": sum(x["resolved_at_n0"] for x in public),
                         "resolved_experiment_indices": resolved_indices}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", action="store_true", help="Print optimal purchase means and resolved trial counts")
    args = parser.parse_args()
    c = Config(**json.loads(args.config.read_text(encoding="utf-8"))).validate()
    for label, seed, count in (("pilot", c.pilot_seed, c.pilot_experiments),
                               ("full", c.full_seed, c.full_experiments)):
        bundle = generate_set(c, label, seed, count)
        if args.summary:
            print(f"{label}: resolved_at_n0={bundle['metadata']['resolved_at_n0_count']}")
            for row in bundle["metadata"]["mean_optimal_purchases"]:
                print(f"  {row['gate']} cost={row['cost']}: mean optimal purchases={row['mean_optimal_purchases']}")
        out = args.output / label
        out.mkdir(parents=True, exist_ok=True)
        for name, value in bundle.items():
            # Fixed line endings keep bank hashes identical across operating systems.
            (out / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8",
                                              newline="\n")
    generated_readme = Path(__file__).resolve().parents[1] / "docs" / "generated-data.md"
    (args.output / "README.md").write_text(generated_readme.read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    main()
