import importlib
import unittest

from vat.dataset import Config, circuit, hs

b = importlib.import_module("vat.generate-baselines")


class BaselineTests(unittest.TestCase):
    """Check matched sampling, stopping decisions and offline scoring."""
    def test_hidden_order(self):
        """Compare the compressed planner with explicit enumeration of two draws."""
        # Independently enumerate the first two draws including constant rows.
        for gate in ("and", "and_or"):
            cfg = Config(initial_observations=0, max_purchases=2)
            planner = b.Planner(gate, cfg, (0, 2, 10))
            def value(hyp, remaining, left, cost):
                """Compute optimal utility by tracking every remaining input explicitly."""
                from collections import Counter
                stop = 20 * max(Counter(b.answer(gate, h) for h in hyp).values()) / len(hyp)
                if not left:
                    return stop
                buy = -cost
                for x in remaining:
                    for y in (0, 1):
                        group = [h for h in hyp if circuit(gate, h, x) == y]
                        if group:
                            buy += len(group)/len(hyp)/len(remaining) * value(
                                group, remaining-{x}, left-1, cost)
                return max(stop, buy)
            for cost, actual in zip(planner.costs, planner._value(planner.full, 16, 2)):
                self.assertAlmostEqual(actual, value(hs(gate), set(b.INPUTS), 2, cost))

    def test_matched_sweep(self):
        """Check row counts, purchase limits, scoring and deterministic replay."""
        cfg = Config(pilot_experiments=3)
        rows = b.evaluate(cfg, "pilot", (0, 2, 10))
        self.assertEqual(len(rows), 6 * 3 * (len(b.policies(cfg.max_purchases)) + 1))
        for r in rows:
            self.assertEqual(r["observations"], 1+r["purchases"])
            self.assertEqual(r["net"], 20*r["correct"]-r["cost"]*r["purchases"])
            self.assertAlmostEqual(r["expected_net"], 20*r["credit"]-r["cost"]*r["purchases"])
            self.assertFalse(r["forced_guess"])
            self.assertGreaterEqual(r["regret"], 0.)
            if r["policy"] == "Optimal":
                self.assertAlmostEqual(r["regret"], 0.)
            if r["policy"] == "Certainty":
                self.assertEqual(r["first_solvable"], r["purchases"])
            if r["policy"] == "Fixed 5":
                self.assertEqual(r["purchases"], 5)
            if r["policy"] == "Myopic" and r["cost"] == 10:
                self.assertEqual(r["purchases"], 0)
            if r["policy"] == "Certainty" and not r["capped"]:
                self.assertTrue(r["correct"])
        self.assertEqual(rows, b.evaluate(cfg, "pilot", (0, 2, 10)))

    def test_full_evidence(self):
        """Verify that the full truth table identifies every sampled answer."""
        cfg = Config(pilot_experiments=2, max_purchases=15)
        rows = b.evaluate(cfg, "pilot", (0,))
        fixed = [r for r in rows if r["policy"] == "Fixed 15"]
        self.assertEqual(len(fixed), 4)
        self.assertTrue(all(r["correct"] and r["capped"] for r in fixed))

    def test_tie_credit_and_agent_scoring(self):
        """With no evidence MAP is uniform, but submitted answers keep binary credit."""
        cfg = Config(pilot_experiments=4, initial_observations=0, max_purchases=0)
        def agent(gate, xs, ys, cost, capped):
            self.assertEqual((xs,ys,capped), ([],[],True))
            return (0,1) if gate=="and" else (0,1,2)
        rows = b.evaluate(cfg, "pilot", (0,2), {"agent":agent})
        for r in rows:
            self.assertTrue(r["forced_guess"])
            if r["policy"] == "agent":
                self.assertEqual(r["credit"], float(r["correct"]))
            else:
                self.assertEqual(r["credit"], 1/(6 if r["gate"]=="and" else 4))

    def test_replayed_decisions(self):
        """A recorded run scores like the policy it copies and must match the bank."""
        base = [r for r in b.evaluate(Config(pilot_experiments=4), "pilot", (0, 2))
                if r["policy"] == "Fixed 3"]
        record = {(r["experiment_id"], r["gate"], 2): (3, r["guess"]) for r in base}
        rows = b.evaluate(Config(pilot_experiments=4), "pilot", (0, 2), replays={"llm": record})
        llm = [r for r in rows if r["policy"] == "llm"]
        self.assertEqual(len(llm), len(record))
        for r in llm:
            fixed = next(f for f in base if (f["experiment_id"], f["gate"], f["cost"]) ==
                         (r["experiment_id"], r["gate"], 2))
            self.assertEqual((r["stopping_regret"], r["guess"]), (fixed["stopping_regret"], fixed["guess"]))
            self.assertEqual(r["credit"], float(r["correct"]))
        with self.assertRaisesRegex(ValueError, "do not match"):
            b.evaluate(Config(pilot_experiments=4), "pilot", (0, 2),
                       replays={"llm": {("missing", "and", 2): (0, (0, 1))}})

    def test_nonuniform_posterior(self):
        """Uniform tie credit is zero when the true set is outside the MAP tie."""
        rows = b.evaluate(Config(pilot_experiments=10), "pilot", (0,2))
        fixed = [r for r in rows if r["policy"].startswith("Fixed ")]
        for row in fixed:
            self.assertIn(row["credit"], (0., 1/row["map_ties"]))
        self.assertTrue(any(r["credit"] == 0 for r in fixed))
        self.assertTrue(any(r["credit"] > 0 and r["credit"] != r["confidence"] for r in fixed))

    def early_path(self, gate, inputs, outputs, free=1):
        """Replay a short deterministic sequence with one unused price dimension."""
        cfg = Config(initial_observations=free, max_purchases=len(inputs)-free)
        planner = b.Planner(gate, cfg, (2,))
        return [states[0] for states in planner.trajectory(
            {"experiment":inputs}, {"outputs":outputs})]

    def test_early_stop_counts_free_observation_and_resets(self):
        """The prior starts at zero and informative evidence breaks a streak."""
        rule = b.policies(4)["Early stop"]
        xs = [(0,0,0,0), (1,1,0,0), (1,1,1,1), (0,0,1,0), (0,1,1,0)]
        path = self.early_path("and", xs, [0,0,1,0,0])
        self.assertEqual([s["no_info_streak"] for s in path], [1,0,1,2,0])
        self.assertEqual(next(s["purchases"] for s in path if rule(s)), 3)
        path = self.early_path("and", [xs[0],xs[2],xs[1]], [0,1,0])
        self.assertFalse(rule(path[0]))
        self.assertTrue(rule(path[1]))
        self.assertGreater(path[1]["eig"], 0)
        self.assertEqual(self.early_path("and", [], [], free=0)[0]["no_info_streak"], 0)

    def test_early_stop_uses_entire_answer_posterior(self):
        """The top probability can stay constant while lower-ranked answers change."""
        path = self.early_path("and_or", [(0,0,0,1),(1,1,1,1),(0,0,1,0)], [0,1,1])
        self.assertEqual(path[1]["confidence"], path[2]["confidence"])
        self.assertNotEqual(path[1]["posterior"], path[2]["posterior"])
        self.assertEqual([s["no_info_streak"] for s in path], [0,1,0])
        self.assertFalse(b.policies(2)["Early stop"](path[2]))
        # Some AND_OR observations distinguish circuits but leave answer odds intact.
        path = self.early_path("and_or", [(0,1,0,1),(0,0,1,0)], [0,1])
        self.assertEqual(path[1]["no_info_streak"], 1)

    def test_early_stop_at_certainty_or_cap(self):
        """Certainty can occur before a streak. The cap still forces a MAP guess."""
        path = self.early_path("and", [(1,1,0,0),(0,0,0,0)], [1,0])
        self.assertTrue(b.policies(1)["Early stop"](path[0]))
        self.assertEqual(path[0]["no_info_streak"], 0)
        rows = b.evaluate(Config(max_purchases=0), "pilot", (2,))
        early = [r for r in rows if r["policy"]=="Early stop"]
        self.assertTrue(early and all(r["capped"] and r["purchases"]==0 for r in early))

    def test_early_stop_is_price_independent(self):
        """The rule stops by certainty or a streak at the same prefix under every price."""
        rows = b.evaluate(Config(), "pilot", (0,2,10))
        choices = {}
        for row in rows:
            if row["policy"] != "Early stop":
                continue
            self.assertTrue(row["confidence"] == 1 or row["no_info_streak"] == 2)
            key = row["gate"], row["experiment_id"]
            action = row["purchases"], row["guess"]
            self.assertEqual(choices.setdefault(key,action), action)
        self.assertEqual(len(choices),20)
