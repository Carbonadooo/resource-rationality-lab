import unittest
from fractions import Fraction
from itertools import product

from vat.engine import Config, Game
from vat.oracle import PermutationOracle, WebOracle, score_record


def trial(bits, y):
    return {"inputs": tuple(map(int, bits)), "output": y}


def oracle(cost=2, **kwargs):
    config = Config(variables=4, total_trials=16, initial_trials=1,
                               function="XOR", cost=cost)
    return PermutationOracle(config, **kwargs)


class PermutationOracleTests(unittest.TestCase):
    def test_guess_ties_and_cost_sensitivity(self):
        evidence = [trial("1000", 1)]
        posterior, cheap = oracle().evaluate(evidence)
        self.assertEqual(sum(posterior.values()), 1)
        self.assertEqual(len(posterior), 6)
        self.assertEqual(posterior[0, 1], Fraction(1, 3))
        self.assertEqual(posterior[1, 2], 0)
        self.assertEqual(cheap[0, 1], cheap[0, 2])
        self.assertEqual(max(cheap.values()), cheap["buy"])
        other, costly = oracle(cost=100).evaluate(evidence)
        self.assertEqual(other, posterior)
        self.assertEqual(max(costly.values()), costly[0, 1])

    def test_multistep_value_by_hand(self):
        # Three pairs. For XOR, six of eight rows split them 1:2 and
        # two constant rows are uninformative. Four of the six split a
        # given ambiguous pair of hypotheses. At zero cost all resolve.
        config = Config(variables=3, total_trials=8, initial_trials=0,
                                   function="XOR", cost=0, wrong_reward=-10)
        _, values = PermutationOracle(config).evaluate([])
        self.assertEqual(values["buy"], 100)
        self.assertEqual(values[0, 1], Fraction(80, 3))

    def test_exact_one_purchase_budget(self):
        config = Config(variables=3, total_trials=8, initial_trials=0,
                                   function="XOR", cost=2)
        _, values = PermutationOracle(config, starting_bank=3).evaluate([])
        self.assertNotIn("guarantee", values)
        self.assertEqual(values[0, 1], 1)
        # One point left; six splits yield expected accuracy 2/3, two yield 1/3.
        self.assertEqual(values["buy"], Fraction(7, 12))

    def test_bank_and_additive_payoffs_after_resolution(self):
        evidence = [trial("1000", 1), trial("0100", 1)]
        _, values = oracle().evaluate(evidence)
        self.assertEqual(values[0, 1], 100)
        self.assertEqual(values["buy"], 98)
        self.assertEqual(values["guarantee"], 25)
        _, values = oracle(starting_bank=3).evaluate(evidence)
        self.assertEqual(values[0, 1], 1)
        self.assertEqual(values[2, 3], 0)
        self.assertNotIn("buy", values)
        self.assertNotIn("guarantee", values)

    def test_full_sequence_and_invalid_prefixes(self):
        solver = oracle()
        evidence = [{"inputs": row, "output": row[0] ^ row[1]}
                    for row in product((0, 1), repeat=4)]
        posterior, values = solver.evaluate(evidence)
        self.assertEqual(posterior[0, 1], 1)
        self.assertNotIn("buy", values)
        for invalid in ([], [evidence[0]] * 2, [trial("0000", 1)]):
            with self.assertRaises(ValueError):
                solver.evaluate(invalid)


class WebOracleTests(unittest.TestCase):
    def test_compressed_policy_matches_explicit_remaining_rows(self):
        for fn in ("XOR", "AND", "A_AND_NOT_B"):
            config = Config(variables=3, total_trials=8, function=fn)
            explicit = PermutationOracle(config)
            compressed = WebOracle(config)
            rows = list(product((0, 1), repeat=3))
            evidence = []
            for row in rows:
                self.assertEqual(compressed.evaluate(evidence), explicit.evaluate(evidence))
                evidence.append({"inputs": row, "output": compressed.rule[2 * row[0] + row[2]]})
            self.assertEqual(compressed.evaluate(evidence), explicit.evaluate(evidence))

    def test_six_switches_and_price_reversal(self):
        posterior, cheap = WebOracle(Config()).evaluate([])
        self.assertEqual(set(posterior.values()), {Fraction(1, 15)})
        self.assertEqual(max(cheap.values()), cheap["buy"])
        _, costly = WebOracle(Config(cost=100)).evaluate([])
        self.assertEqual(max(costly.values()), costly["guarantee"])
        with self.assertRaises(ValueError):
            WebOracle(Config()).evaluate([trial("000000", 0)] * 2)

    def test_legacy_record_keeps_free_trials_and_repeated_rows(self):
        record = dict(generator="vat-v1", schema_version=2,
                      config=dict(variables=3, total_trials=2, initial_trials=2),
                      evidence=[trial("000", 0)] * 2,
                      events=[dict(action="guess", pair=[0, 2], revealed_before=2)])
        step, = score_record(record)
        self.assertEqual(step["regret_points"], 0)
        self.assertEqual(step["pair_probabilities"]["guess V0 + V2"], 1 / 3)

    def test_two_steps_against_direct_observation_tree(self):
        rows = list(product((0, 1), repeat=3))
        pairs = ((0, 1), (0, 2), (1, 2))

        def brute_buy(candidates, left):
            total = 0
            for row in rows:
                for y in (0, 1):
                    group = [p for p in candidates if (row[p[0]] ^ row[p[1]]) == y]
                    if group:
                        guess = -5 + Fraction(105, len(group))
                        best = max(40, guess)
                        if left > 1:
                            best = max(best, brute_buy(group, left - 1))
                        total += len(group) * best
            return Fraction(total, 8 * len(candidates)) - Fraction(5, 2)

        config = Config(variables=3, initial_trials=0, total_trials=2,
                                   cost=2.5, wrong_reward=-5, guaranteed_reward=40)
        _, values = WebOracle(config, with_replacement=True).evaluate([])
        self.assertEqual(values["buy"], brute_buy(pairs, 2))

    def test_repeated_inputs_cost_and_time_limit(self):
        config = Config(variables=4, initial_trials=1, total_trials=3, cost=100)
        solver = WebOracle(config, with_replacement=True)
        row = trial("1000", 1)
        posterior, first = solver.evaluate([row])
        same, last = solver.evaluate([row] * 3)
        self.assertEqual(posterior, same)
        self.assertNotIn("buy", last)
        self.assertLess(first["buy"], first[0, 1])

    def test_replay_uses_only_decision_time_information(self):
        config = Config(variables=6, initial_trials=0, total_trials=3,
                                   function="AND", cost=0, guaranteed_reward=100)
        game = Game(config)
        game.act({"action": "buy"})
        game.act({"action": "guess", "pair": [0, 2]})
        record = game.export()
        for key in ("all_trials", "result"):
            del record[key]
        report = score_record(record)
        self.assertEqual([r["revealed"] for r in report], [0, 1])
        self.assertEqual(set(report[0]["optimal_actions"]), {"guarantee", "buy"})
        self.assertEqual(report[0]["regret_points"], 0)
        record["evidence"] = [trial("111111", 1)]
        record["config"]["seed"] = "unrelated"
        changed = score_record(record)
        self.assertEqual(report[0], changed[0])
        self.assertEqual(changed[1]["guess_probability_gap"], 0)
        self.assertAlmostEqual(changed[1]["regret_points"], 100 - 100 / 15)
