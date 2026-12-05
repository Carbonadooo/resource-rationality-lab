"""Exact offline Bayesian policies for the web game and the shuffled-table task."""
import argparse
from collections import Counter
from functools import cache
from fractions import Fraction
from itertools import combinations, product
import json
from math import factorial
from pathlib import Path

from .engine import Config, FUNCTIONS, GENERATOR, money


class WebOracle:
    """Exact finite-horizon policy for a uniform hidden pair and uniform input rows.

    Bellman totals are integer cents summed over all surviving hypotheses and
    all possible future input sequences. Dividing once gives an exact Q value.
    """

    def __init__(self, config, *, with_replacement=False):
        self.config = config
        self.with_replacement = with_replacement
        self.pairs = tuple(combinations(range(config.variables), 2))
        self.rule = FUNCTIONS[config.function]
        self.correct = int(100 * money(config.correct_reward))
        self.wrong = int(100 * money(config.wrong_reward, nonnegative=False))
        self.stop = int(100 * money(config.guaranteed_reward))
        self.cost = int(100 * money(config.cost))
        self.transitions = cache(self._transitions)
        self.best_total = cache(self._best_total)
        self.orders = [1]
        for left in range(1, config.total_trials + 1):
            seen = config.total_trials - left
            choices = (1 << config.variables) - (0 if with_replacement else seen)
            self.orders.append(self.orders[-1] * choices)

    def _transitions(self, candidates):
        # Marginalize switches absent from every surviving hypothesis.
        pairs = [(i, a, b) for i, (a, b) in enumerate(self.pairs) if candidates & (1 << i)]
        active = sorted({v for _, a, b in pairs for v in (a, b)})
        positions = {v: i for i, v in enumerate(active)}
        projected = [(1 << i, positions[a], positions[b]) for i, a, b in pairs]
        multiplicity = 1 << (self.config.variables - len(active))
        counts = Counter()
        for row in product((0, 1), repeat=len(active)):
            positive = sum(bit for bit, a, b in projected if self.rule[2 * row[a] + row[b]])
            for subset in (positive, candidates ^ positive):
                if subset:
                    counts[subset] += multiplicity
        return counts

    def _terminal(self, count):
        return max(self.correct + (count - 1) * self.wrong, count * self.stop)

    def _best_total(self, candidates, left):
        count = candidates.bit_count()
        terminal = self._terminal(count)
        # Even perfect information cannot beat this terminal action after one fee.
        if not left or terminal >= count * (max(self.correct, self.stop) - self.cost):
            return terminal * self.orders[left]
        return max(terminal * self.orders[left], self._buy_total(candidates, left))

    def _buy_total(self, candidates, left):
        # Every previously seen row gives the same output for all survivors.
        # Removing those rows affects only the transition back to this same
        # candidate set. Thus (candidate set, rows seen) suffices for exact DP.
        seen = self.config.total_trials - left
        future = 0
        for subset, multiplicity in self.transitions(candidates).items():
            if subset == candidates and not self.with_replacement:
                multiplicity -= seen
            if multiplicity:
                future += multiplicity * self.best_total(subset, left - 1)
        return future - self.cost * candidates.bit_count() * self.orders[left]

    def evaluate(self, evidence):
        """Return posterior probabilities and action values before previously paid costs."""
        c = self.config
        if not c.initial_trials <= len(evidence) <= c.total_trials:
            raise ValueError("Evidence length must be between the free and total trial counts.")
        candidates = (1 << len(self.pairs)) - 1
        observed = set()
        for trial in evidence:
            row, y = trial["inputs"], trial["output"]
            if len(row) != c.variables or any(bit not in (0, 1) for bit in row) or y not in (0, 1):
                raise ValueError("Expected one binary input per switch and a binary output.")
            if not self.with_replacement and tuple(row) in observed:
                raise ValueError("A shuffled VAT series cannot repeat an input row.")
            observed.add(tuple(row))
            candidates &= sum(1 << i for i, (a, b) in enumerate(self.pairs)
                              if self.rule[2 * row[a] + row[b]] == y)
        count = candidates.bit_count()
        if not count:
            raise ValueError("Evidence contradicts every candidate pair.")
        posterior = {pair: Fraction(int(bool(candidates & (1 << i))), count)
                     for i, pair in enumerate(self.pairs)}
        values = {pair: (self.wrong + (self.correct - self.wrong) * p) / 100
                  for pair, p in posterior.items()}
        values["guarantee"] = Fraction(self.stop, 100)
        left = c.total_trials - len(evidence)
        if left:
            if self._terminal(count) == count * max(self.correct, self.stop):
                values["buy"] = max(values.values()) - Fraction(self.cost, 100)
            else:
                values["buy"] = Fraction(self._buy_total(candidates, left), 100 * count * self.orders[left])
        return posterior, values


class PermutationOracle:
    """Evaluate a visible prefix under the game payoffs or Ethan's DQN bank rule.

    Hidden pairs are uniform and independent of the permutation. The solver
    receives neither the realized order nor the hidden pair. Values use points
    from the current decision onward. For the bank rule they are final payouts.
    """

    def __init__(self, config, *, starting_bank=None):
        if config.variables not in (3, 4) or config.total_trials != 2 ** config.variables:
            raise ValueError("Use 3 or 4 variables and one trial per distinct input.")
        self.config = config
        self.pairs = tuple(combinations(range(config.variables), 2))
        rows = tuple(product((0, 1), repeat=config.variables))
        self.row_ids = {row: i for i, row in enumerate(rows)}
        table = FUNCTIONS[config.function]
        self.ones = tuple(sum(1 << h for h, (a, b) in enumerate(self.pairs)
                              if table[2 * row[a] + row[b]]) for row in rows)
        self.full_pairs = (1 << len(self.pairs)) - 1
        self.full_rows = (1 << len(rows)) - 1
        self.factorials = tuple(factorial(i) for i in range(len(rows) + 1))
        self.cost = int(100 * money(config.cost))
        self.correct = int(100 * money(config.correct_reward))
        self.wrong = int(100 * money(config.wrong_reward, nonnegative=False))
        self.stop = int(100 * money(config.guaranteed_reward))
        self.bank = None if starting_bank is None else int(100 * money(starting_bank))
        self.best_total = cache(self._best_total)

    def _payoffs(self, remaining_count):
        if self.bank is None:
            return self.correct, self.wrong, self.stop
        paid = self.config.total_trials - remaining_count - self.config.initial_trials
        return self.bank - self.cost * paid, 0, None

    def _buy_total(self, candidates, remaining):
        # Every (hidden pair, permutation of remaining inputs) is equally likely.
        # Sum child values over possible next observations in integer cents.
        branches = remaining
        total = 0
        while branches:
            bit = branches & -branches
            branches -= bit
            positive = candidates & self.ones[bit.bit_length() - 1]
            for subset in (positive, candidates ^ positive):
                if subset:
                    total += self.best_total(subset, remaining ^ bit)
        if self.bank is None:
            total -= self.cost * candidates.bit_count() * self.factorials[remaining.bit_count()]
        return total

    def _best_total(self, candidates, remaining):
        count = candidates.bit_count()
        left = remaining.bit_count()
        correct, wrong, stop = self._payoffs(left)
        terminal = correct + (count - 1) * wrong
        if stop is not None:
            terminal = max(terminal, count * stop)
        total = terminal * self.factorials[left]
        if count == 1 or not left or (stop is not None and stop >= correct):
            return total
        if self.bank is not None and correct < self.cost:
            return total
        return max(total, self._buy_total(candidates, remaining))

    def evaluate(self, evidence):
        """Return posterior by pair and expected points by action (pairs, buy, guarantee)."""
        remaining = self.full_rows
        candidates = self.full_pairs
        for trial in evidence:
            row = tuple(trial["inputs"])
            y = trial["output"]
            if row not in self.row_ids or y not in (0, 1):
                raise ValueError("Expected a binary input row and output.")
            index = self.row_ids[row]
            bit = 1 << index
            if not remaining & bit:
                raise ValueError("Each row may occur only once in a permutation.")
            remaining ^= bit
            matching = self.ones[index] if y else self.full_pairs ^ self.ones[index]
            candidates &= matching
        if not candidates:
            raise ValueError("Evidence contradicts every candidate pair.")
        left = remaining.bit_count()
        if self.config.total_trials - left < self.config.initial_trials:
            raise ValueError("Supply all free observations before evaluating a decision.")
        correct, wrong, stop = self._payoffs(left)
        if self.bank is not None and correct < 0:
            raise ValueError("This prefix exceeds the starting bank.")
        count = candidates.bit_count()
        posterior = {pair: Fraction(int(bool(candidates & (1 << i))), count)
                     for i, pair in enumerate(self.pairs)}
        values = {pair: (wrong + (correct - wrong) * p) / 100 for pair, p in posterior.items()}
        if stop is not None:
            values["guarantee"] = Fraction(stop, 100)
        if left and (self.bank is None or correct >= self.cost):
            total = self._buy_total(candidates, remaining)
            values["buy"] = Fraction(total, 100 * count * self.factorials[left])
        return posterior, values


def action_label(action):
    if isinstance(action, tuple):
        return f"guess V{action[0]} + V{action[1]}"
    return action


def describe(posterior, values):
    best = max(values.values())
    return {
        "pair_probabilities": {action_label(k): float(v) for k, v in posterior.items()},
        "action_values_points": {action_label(k): float(v) for k, v in values.items()},
        "optimal_actions": [action_label(k) for k, v in values.items() if v == best],
    }


def score_record(record):
    """Replay fixed-price decisions using only the evidence visible before each action."""
    config = dict(record["config"])
    legacy = record.get("generator") == "vat-v1"
    version = record.get("schema_version")
    if legacy and version == 1 and config.get("price_mode") == "fixed":
        for key in ("price_mode", "increment", "custom_prices"):
            config.pop(key, None)
    elif not ((legacy and version == 2) or (record.get("generator") == GENERATOR and version == 3)):
        raise ValueError("Expected a supported fixed-price web game export.")

    config = Config.parse(config, legacy=legacy)
    oracle = WebOracle(config, with_replacement=legacy)
    evidence = record["evidence"]
    seen = config.initial_trials
    decisions = []
    for event in record["events"]:
        if seen > len(evidence) or event["revealed_before"] != seen:
            raise ValueError("Decision history does not match the evidence count.")
        posterior, values = oracle.evaluate(evidence[:seen])
        action = event["action"]
        if action == "guess":
            action = tuple(sorted(event["pair"]))
        if action not in values:
            raise ValueError("Recorded action was unavailable at this decision.")
        step = describe(posterior, values)
        step.update(revealed=seen, chosen_action=action_label(action),
                    regret_points=float(max(values.values()) - values[action]))
        if isinstance(action, tuple):
            step["guess_probability_gap"] = float(max(posterior.values()) - posterior[action])
        decisions.append(step)
        seen += int(action == "buy")
    return decisions


def main():
    parser = argparse.ArgumentParser(description="Compute an exact offline VAT baseline.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("record", nargs="?", type=Path, help="fixed-price web game JSON export")
    source.add_argument("--ethan", action="store_true", help="evaluate the notebook's opening decision")
    source.add_argument("--opening", action="store_true", help="evaluate the default six-variable opening")
    args = parser.parse_args()
    try:
        if args.opening:
            result = describe(*WebOracle(Config()).evaluate([]))
        elif args.ethan:
            config = Config.parse(dict(variables=4, function="AND", total_trials=16,
                                       initial_trials=0, cost=1), legacy=True)
            result = describe(*PermutationOracle(config, starting_bank=16).evaluate([]))
        else:
            result = score_record(json.loads(args.record.read_text(encoding="utf-8-sig")))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"Cannot evaluate task: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
