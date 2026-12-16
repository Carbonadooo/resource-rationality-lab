from dataclasses import replace
from itertools import product
import unittest
import json
import re
from pathlib import Path
from operator import and_

from notebooks import vat_sequencing
from vat.dataset import Config, answer, circuit, generate_set, generalized_analyze, hs


class DatasetTests(unittest.TestCase):
    def config(self, **kw):
        return replace(Config(), full_experiments=4, pilot_experiments=2, **kw)

    def test_notebook_golden_for_and(self):
        experiment = tuple(product((0, 1), repeat=4))
        expected = vat_sequencing.analyze_experiment(experiment, (0, 1), and_)
        actual = generalized_analyze(experiment, hs("and"), (0, 1), "and")
        self.assertEqual(actual, [{**row, "beliefs": {str(k): v for k, v in row["beliefs"].items()}}
                                  for row in expected])
        generated = generate_set(self.config(), "test", 42, 4)
        record = next(x for x in generated["analysis"]["records"] if x["gate"] == "and" and x["experiment_id"] == "test-000" and x["cost"] == 0)
        private = next(x for x in generated["answer_key"]["trials"] if x["experiment_id"] == "test-000" and x["gate"] == "and")
        # Compare a generated fixed order and hidden pair directly with the notebook helper.
        exp = tuple(map(tuple, next(x["experiment"] for x in generated["manifest"]["trials"] if x["experiment_id"] == "test-000" and x["gate"] == "and")))
        pair = tuple(private["hidden_hypothesis"])
        golden = vat_sequencing.analyze_experiment(exp, pair, and_)
        notebook_fields = ("observations_seen", "beliefs", "confidence", "entropy_bits", "expected_next_gain_bits")
        for generated_row, golden_row in zip(record["records"], golden):
            self.assertEqual({k: generated_row[k] for k in notebook_fields},
                             {**golden_row, "beliefs": {str(k): v for k, v in golden_row["beliefs"].items()}})
            expected_eu = golden_row["expected_next_gain_bits"] if golden_row["observations_seen"] < 16 else None
            self.assertEqual(generated_row["eu_continue"], expected_eu)
        self.assertEqual(len(expected), 17)

    def test_permutations_and_seed_determinism(self):
        c = self.config()
        a = generate_set(c, "pilot", c.pilot_seed, c.pilot_experiments)
        self.assertEqual(a, generate_set(c, "pilot", c.pilot_seed, c.pilot_experiments))
        b = generate_set(c, "pilot", c.pilot_seed + 1, c.pilot_experiments)
        seqs = [r["experiment"] for r in a["manifest"]["trials"]]
        for seq in seqs:
            self.assertEqual(len(seq), 16)
            self.assertEqual({tuple(x) for x in seq}, set(product((0, 1), repeat=4)))
        self.assertNotEqual(seqs, [r["experiment"] for r in b["manifest"]["trials"]])

    def test_matching_conditions_and_gate_orderings(self):
        d = generate_set(self.config(), "test", 99, 4)
        for i in range(4):
            and_trial, complex_trial = d["manifest"]["trials"][2*i:2*i+2]
            self.assertEqual(and_trial["experiment_id"], complex_trial["experiment_id"])
            self.assertEqual(and_trial["experiment"], complex_trial["experiment"])
            self.assertEqual(and_trial["gate"], "and")
            self.assertEqual(complex_trial["gate"], "and_or")
        for row in d["runs"]["runs"]:
            expected = {("neutral", 0)} if row["cost"] == 0 else {("gain", row["cost"]), ("loss", row["cost"])}
            peers = [x for x in d["runs"]["runs"] if x["experiment_id"] == row["experiment_id"] and x["gate"] == row["gate"]]
            self.assertEqual({(x["framing"], x["cost"]) for x in peers if x["cost"] == row["cost"]}, expected)
        self.assertEqual(len(hs("and_or")), 12)
        self.assertEqual(len({answer("and_or", h) for h in hs("and_or")}), 4)

    def test_no_answer_leakage_and_prompt_payoff_equivalence(self):
        d = generate_set(self.config(), "test", 13, 4)
        self.assertTrue(all(set(r) == {"experiment_id", "gate", "experiment", "initial_observations", "resolved_at_n0"}
                            for r in d["manifest"]["trials"]))
        private_pairs = {tuple(k["hidden_hypothesis"]) for k in d["answer_key"]["trials"]}
        prompts = [r["payoff_text"] for r in d["runs"]["runs"]]
        public_text = json.dumps({"manifest": d["manifest"], "runs": d["runs"]})
        for h in private_pairs:
            self.assertNotIn(str(list(h)), public_text)
            self.assertNotIn(str(list(h)), "\n".join(prompts))
        c = self.config()
        for run in d["runs"]["runs"]:
            if run["cost"] == 0:
                continue
            text = run["payoff_text"]
            cap = int(re.search(r"at most (\d+) observations", text).group(1))
            cost = int(re.search(r"(?:earn|lose) (\d+) points", text).group(1))
            if run["framing"] == "loss":
                initial = int(re.search(r"start with (\d+) points", text).group(1))
                self.assertEqual(initial, cap * cost)
            correct = int(re.search(r"Correct answer reward: (-?\d+)", text).group(1))
            wrong = int(re.search(r"Wrong answer reward: (-?\d+)", text).group(1))
            for taken in range(cap + 1):
                gain_payoff = correct + cost * (cap-taken)
                loss_payoff = correct + cap * cost - cost * taken
                self.assertEqual(gain_payoff, loss_payoff)
                self.assertEqual(wrong + cost * (cap-taken), wrong + cap * cost - cost * taken)
        self.assertEqual(sum(1 for r in d["runs"]["runs"] if r["cost"] == 0), 8)

    def test_resolved_flag_and_optional_filter(self):
        c = self.config(initial_observations=16, max_purchases=0)
        flagged = generate_set(c, "flag", 2, 2)
        self.assertTrue(all(r["resolved_at_n0"] for r in flagged["manifest"]["trials"]))
        filtered = generate_set(replace(c, exclude_resolved_at_n0=True), "flag", 2, 2)
        self.assertEqual(filtered["manifest"]["trials"], [])
        self.assertEqual(filtered["runs"]["runs"], [])
        c2 = replace(self.config(), full_experiments=50, pilot_experiments=0, initial_observations=1)
        full = generate_set(c2, "filter", 0, 50)
        filtered = generate_set(replace(c2, exclude_resolved_at_n0=True), "filter", 0, 50)
        remaining_ids = {row["experiment_id"] for row in filtered["manifest"]["trials"]}
        for index in range(50):
            eid = f"filter-{index:03d}"
            pair_rows = [r for r in full["manifest"]["trials"] if r["experiment_id"] == eid]
            if any(r["resolved_at_n0"] for r in pair_rows):
                self.assertNotIn(eid, remaining_ids)
            else:
                self.assertIn(eid, remaining_ids)

    def test_lambda_modes_and_function_level_fields(self):
        d = generate_set(replace(self.config(), lambda_mode="scaled"), "lambda", 31, 2)
        record = next(x for x in d["analysis"]["records"] if x["gate"] == "and_or" and x["cost"] == 2)
        row = record["records"][0]
        self.assertIn("eu_continue_scaled", row)
        self.assertIn("expected_next_gain_bits_function", row)
        self.assertAlmostEqual(row["eu_continue"], row["eu_continue_scaled"])
        self.assertEqual(len(row["beliefs"]), 4)
        self.assertEqual(len(row["beliefs_function"]), 12)
        fixed = generate_set(self.config(), "lambda", 31, 2)
        fixed_row = next(x for x in fixed["analysis"]["records"] if x["gate"] == "and_or" and x["cost"] == 2)["records"][0]
        self.assertEqual(fixed_row["eu_continue"], fixed_row["expected_next_gain_bits"] - 2)

    def test_checked_in_config_prompts_and_run_caps(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "dataset.json"
        config = Config(**json.loads(path.read_text(encoding="utf-8"))).validate()
        self.assertEqual(config.prompts, Config().prompts)
        for label, seed, count in (("pilot", config.pilot_seed, config.pilot_experiments),
                                   ("full", config.full_seed, config.full_experiments)):
            data = generate_set(config, label, seed, count)
            for run in data["runs"]["runs"]:
                self.assertIn(f"with at most {config.max_purchases} observations", run["payoff_text"])


if __name__ == "__main__":
    unittest.main()
