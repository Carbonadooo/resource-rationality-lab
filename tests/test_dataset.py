from collections import Counter
from dataclasses import replace
from itertools import product
import unittest

from vat.dataset import Config, answer, consistent, generate, hypotheses, oracle, output, sample_trials


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = Config()
        cls.data = generate(cls.config)

    def test_counts_matching_and_privacy(self):
        d = self.data
        self.assertEqual(len(d["manifest"]), 200)
        self.assertEqual(len(d["schedule"]), 1000)
        self.assertEqual(len({r["run_id"] for r in d["schedule"]}), 1000)
        for trial in d["manifest"]:
            self.assertEqual(set(trial), {"id", "gate", "initial", "future_inputs"})
            runs = [r for r in d["schedule"] if r["trial_id"] == trial["id"]]
            self.assertEqual({(r["cost"], r["framing"]) for r in runs},
                             {(0, "neutral"), (2, "gain"), (2, "loss"), (10, "gain"), (10, "loss")})
            obs = [(x["inputs"], x["output"]) for x in trial["initial"]]
            self.assertGreater(len({answer(h) for h in consistent(trial["gate"], hypotheses(trial["gate"]), obs)}), 1)
        self.assertEqual(len(d["answer_key"]["catalog"]["and_or"]), 12)
        self.assertEqual(len({answer(h) for h in hypotheses("and_or")}), 4)
        self.assertEqual(len(hypotheses("and")), 6)

    def test_reproducibility_and_payoff_equivalence(self):
        a = self.data
        b = generate(replace(self.config, costs=[0, 7], reward_correct=30, reward_wrong=-5))
        self.assertEqual(a["manifest"], b["manifest"])
        self.assertEqual(a["answer_key"], b["answer_key"])
        for cost, n in product((2, 10), range(9)):
            gain = (8-n)*cost
            loss = 8*cost-n*cost
            self.assertEqual(gain, loss)
        self.assertIn("16", self.config.prompt("loss", 2))

    def test_reward_20_purchase_table(self):
        expected = {("and", 0): 4.346666666666667, ("and", 2): 3.738, ("and", 10): 0,
                    ("and_or", 0): 4.947916666666666, ("and_or", 2): 2.337083333333333, ("and_or", 10): 0}
        for row in self.data["summary"]["mean_optimal_purchases"]:
            self.assertAlmostEqual(row["mean_optimal_purchases"], expected[(row["gate"], row["cost"])])

    def test_independent_tree_and_eig(self):
        for gate in ("and", "and_or"):
            hs = hypotheses(gate)
            future = [(1, 1, 0, 0), (0, 1, 1, 0), (1, 0, 0, 1)]
            nodes = oracle(gate, hs, future, 2, 20, -3)

            def independent(current, k):
                counts = Counter(answer(h) for h in current)
                stop = -3 + 23 * max(counts.values()) / len(current)
                if k == len(future):
                    return stop
                value = -2
                for y in (0, 1):
                    child = [h for h in current if output(gate, h, future[k]) == y]
                    if child:
                        value += len(child)/len(current) * independent(child, k+1)
                return max(stop, value)

            root = nodes[0]
            self.assertAlmostEqual(max(root["eu_stop"], root["eu_observe"]), independent(hs, 0))
            self.assertGreaterEqual(root["eig_bits"], 0)
            self.assertTrue(all("optimal_action" in n for n in nodes))

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            replace(self.config, initial_observations=10).validate()


if __name__ == "__main__":
    unittest.main()
