"""Offline stopping policies for the matched four-switch VAT study."""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import log2
from random import Random

from vat.dataset import answer, circuit, generate_set, hs

COSTS = (0, .5, 1, 2, 3, 5, 10)
INPUTS = tuple(product((0, 1), repeat=4))
EPS = 1e-10


def policies(cap):
    """Return stopping predicates for comparing information acquisition strategies.

    Each rule returns True to submit a maximum a posteriori (MAP) switch set.
    The evaluator always stops at the cap. The rules share the same posterior
    over switch sets, so their differences isolate when to stop.

    Immediate MAP measures what the free evidence alone can achieve.
    Fixed k buys exactly k more rows, even after certainty, to measure the
    value of a fixed budget without adapting to the observed evidence.

    Confidence t models satisficing at a preset posterior probability.
    The 0.67 label denotes exactly 2/3. Certainty waits until only one
    answer remains possible, providing a price-insensitive reference.
    Early stop also accepts an uncertain guess after two consecutive rows
    leave all answer probabilities unchanged, testing sensitivity to stalls.

    Zero EIG stops when the next draw has no expected information gain.
    Scaled EIG buys only when the expected bits, converted to points,
    exceed the price. These rules value reductions in answer uncertainty.

    Myopic buys if one draw followed by a MAP guess improves expected net
    points. Optimal also values the option to buy again, isolating the
    benefit of planning ahead. Both stop on ties within EPS.

    Random is scored separately in evaluate() because it ignores evidence
    and samples uniformly from all valid answers as a chance reference.
    """
    return {
        "Immediate MAP": lambda s: True,
        **{f"Fixed {k}": lambda s, k=k: s["purchases"] >= k for k in range(1, cap+1)},
        **{f"Confidence {t:.2f}": lambda s, t=t: s["confidence"] + EPS >= t
           for t in (.5, 2/3, .75, .90, .95)},
        "Certainty": lambda s: s["confidence"] == 1,
        "Early stop": lambda s: s["confidence"] == 1 or s["no_info_streak"] >= 2,
        "Zero EIG": lambda s: s["eig"] <= EPS,
        "Scaled EIG": lambda s: s["eig"] * s["points_per_bit"] <= s["cost"] + EPS,
        "Myopic": lambda s: s["eu_stop"] + EPS >= s["eu_one_more"],
        "Optimal": lambda s: s["eu_stop"] + EPS >= s["eu_continue"],
    }


class Planner:
    """Plan purchases for one gate under a uniform prior over circuits.

    A bit mask tracks circuits consistent with revealed evidence. Several
    AND_OR circuits can imply the same answer, so decisions use posterior
    mass aggregated by switch set. Inputs arrive without replacement."""

    def __init__(self, gate, config, costs=COSTS):
        """Index each input by the circuits that light it and cache values per planner.

        The order of costs determines the order of all returned utility vectors.
        Keep the configuration fixed for the lifetime of the planner."""
        self.config, self.costs = config, tuple(costs)
        self.answers = tuple(answer(gate, h) for h in hs(gate))
        self.options = sorted(set(self.answers))
        self.full = (1 << len(self.answers)) - 1
        self.masks = {x: sum(circuit(gate, h, x) << i for i, h in enumerate(hs(gate)))
                      for x in INPUTS}
        self.span = config.reward_correct - config.reward_wrong
        self._belief = lru_cache(None)(self._belief)
        self._value = lru_cache(None)(self._value)

    def _belief(self, mask):
        """Summarize a nonempty mask of surviving circuits.

        Return counts by answer, MAP confidence, answer entropy in bits and
        expected points for guessing a MAP answer now, excluding sunk costs."""
        counts = Counter(a for i, a in enumerate(self.answers) if mask & (1 << i))
        n = mask.bit_count()
        p = max(counts.values()) / n
        entropy = sum(v/n * log2(n/v) for v in counts.values())
        return counts, p, entropy, self.config.reward_wrong + self.span*p

    def _branches(self, mask, n):
        """Return (posterior mask, probability) pairs for one of n unseen inputs.

        Average over both the unknown next input and its possible outputs.
        Every input that splits the surviving circuits is necessarily unseen,
        so the mask and n suffice even when the actual order is hidden."""
        # Every previously seen input is constant on the surviving circuits.
        # Thus all inputs that still split them must be unseen. The remaining
        # constant inputs lead to the same posterior, regardless of identity.
        weights = Counter()
        for ones in self.masks.values():
            part = mask & ones
            if part and part != mask:
                weights[part] += part.bit_count()
                weights[mask ^ part] += (mask ^ part).bit_count()
        total = n * mask.bit_count()
        weights[mask] = total - sum(weights.values())
        return [(m, w/total) for m, w in weights.items() if w]

    def _value(self, mask, n, left):
        """Return optimal expected points by price with left purchases available.

        Backward induction compares guessing now with buying and then acting
        optimally. A certain answer or exhausted budget ends the recursion."""
        stop = self._belief(mask)[3]
        if not left or self._belief(mask)[1] == 1:
            return (stop,) * len(self.costs)
        return tuple(max(stop, v) for v in self._continue(mask, n, left))

    def _continue(self, mask, n, left):
        """Value a mandatory next purchase followed by optimal play at each price.

        Requires at least one purchase left. Deduct the current price once
        and average future values over possible posterior states."""
        values = [-c for c in self.costs]
        for child, prob in self._branches(mask, n):
            for i, v in enumerate(self._value(child, n-1, left-1)):
                values[i] += prob*v
        return tuple(values)

    def trajectory(self, trial, key):
        """Yield one list of price-specific states per revealed prefix, through the cap.

        Use a matched manifest trial and private key for offline replay. Only
        outputs through the current prefix enter the posterior. Keep all tied MAP answers
        so scoring can average over them without changing the stopping rule. eu_one_more assumes a guess after
        one purchase, while eu_continue allows further optimal purchases.
        Both are None at the cap. Count a no-information observation only
        when the full distribution over answer sets stays the same. The
        first free observation is compared with the uniform-circuit prior."""
        cfg = self.config
        mask = self.full
        no_info_streak = 0
        for seen in range(cfg.initial_observations + cfg.max_purchases + 1):
            if seen:
                ones = self.masks[tuple(trial["experiment"][seen-1])]
                mask &= ones if key["outputs"][seen-1] else ~ones
            counts, p, entropy, stop = self._belief(mask)
            posterior = {a: count / mask.bit_count() for a, count in counts.items()}
            if seen:
                no_info_streak = no_info_streak + 1 if posterior == previous else 0
            previous = posterior
            k = seen - cfg.initial_observations
            if k < 0:
                continue
            n, left = 16-seen, cfg.max_purchases-k
            branches = self._branches(mask, n) if n else []
            eig = entropy - sum(q*self._belief(m)[2] for m, q in branches)
            after = sum(q*self._belief(m)[3] for m, q in branches)
            future = self._continue(mask, n, left) if left else [None]*len(self.costs)
            best = max(counts.values())
            ties = tuple(a for a, count in counts.items() if count == best)
            yield [dict(observations=seen, purchases=k, confidence=p,
                        no_info_streak=no_info_streak, eig=max(0., eig),
                        points_per_bit=self.span/log2(len(self.options)), cost=c,
                        eu_stop=stop, eu_one_more=after-c if left else None,
                        eu_continue=v, map_answers=ties, posterior=posterior, capped=not left)
                   for c, v in zip(self.costs, future)]


def evaluate(config, split="full", costs=COSTS, agents=None, replays=None):
    """Replay the pilot or full split with matched puzzles across all prices.

    Optional agents map labels to callbacks returning a switch
    set or None to buy. Optional replays map labels to recorded decisions,
    {(experiment_id, gate, cost): (purchases, guess)}, such as a language
    model's runs. Prices without a recorded decision are skipped, and every
    recorded decision must match the bank. Return one record per puzzle, policy and price,
    pooling equivalent framings. Confidence and eu_stop describe the MAP
    option even when the agent guesses differently. Net points score the
    actual guess minus purchase costs, excluding framing endowments.
    Credit and expected_net average over MAP ties or a uniform blind guess.
    External agents receive actual credit. Regret sums posterior action losses at
    visited states, including the final choice of answer. Early stop uses
    two consecutive uninformative observations at every price and gate."""
    if split not in ("pilot", "full"):
        raise ValueError(split)
    config.validate()
    seed = getattr(config, split+"_seed")
    data = generate_set(config, split, seed, getattr(config, split+"_experiments"))
    planners = {g: Planner(g, config, costs) for g in ("and", "and_or")}
    rules = policies(config.max_purchases)
    rows, replayed = [], set()
    for trial, key in zip(data["manifest"]["trials"], data["answer_key"]["trials"]):
        gate, tid = trial["gate"], trial["experiment_id"]
        planner = planners[gate]
        blind = Random(f"{seed}:{gate}:{tid}").choice(planner.options)
        truth = tuple(key["answer"])
        for path in zip(*planner.trajectory(trial, key)):
            # Adjacent entries charge only actions that actually occurred.
            buy_loss = [0.]
            for state in path[:-1]:
                loss = max(0., state["eu_stop"] - state["eu_continue"])
                buy_loss.append(buy_loss[-1] + loss)
            chance = 1 / len(planner.options)
            decisions = {"Random": (path[0], blind, chance, chance)}
            for label, rule in rules.items():
                state = next(s for s in path if s["capped"] or rule(s))
                ties = state["map_answers"]
                # Reuse the same draw across policies and prices at this prefix.
                guess = Random(f"{seed}:{gate}:{tid}:{state['purchases']}:tie").choice(ties)
                decisions[label] = state, guess, (truth in ties) / len(ties), state["confidence"]
            for label, agent in (agents or {}).items():
                for k, state in enumerate(path):
                    seen = state["observations"]
                    guess = agent(gate, trial["experiment"][:seen], key["outputs"][:seen],
                                  state["cost"], state["capped"])
                    if guess is not None:
                        break
                if guess is None:
                    raise ValueError(f"{label} did not submit an answer at the cap")
                decisions[label] = path[k], guess, float(guess == truth), path[k]["posterior"].get(guess, 0.)
            for label, record in (replays or {}).items():
                index = tid, gate, path[0]["cost"]
                if index in record:
                    k, guess = record[index]
                    guess = tuple(guess)
                    replayed.add((label, index))
                    decisions[label] = path[k], guess, float(guess == truth), path[k]["posterior"].get(guess, 0.)
            for label, (state, guess, credit, p_answer) in decisions.items():
                k = state["purchases"]
                spent = state["cost"] * k
                correct = guess == truth
                reward = config.reward_correct if correct else config.reward_wrong
                stop_loss = 0. if state["capped"] else max(0., state["eu_continue"] - state["eu_stop"])
                inference_loss = planner.span * (state["confidence"] - p_answer)
                stats = {k: v for k, v in state.items() if k not in ("map_answers", "posterior")}
                rows.append(dict(stats, split=split, experiment_id=tid, gate=gate,
                                 policy=label, guess=guess, correct=correct, net=reward-spent,
                                 credit=credit, answer_probability=p_answer, expected_net=config.reward_wrong + planner.span*credit - spent,
                                 map_ties=len(state["map_answers"]), first_solvable=key["first_solvable_purchases"],
                                 initial_evidence=key["initial_evidence"],
                                 forced_guess=state["capped"] and state["confidence"] < 1,
                                 stopping_regret=buy_loss[k] + stop_loss, inference_regret=inference_loss,
                                 regret=buy_loss[k] + stop_loss + inference_loss))
    missing = sum(len(r) for r in (replays or {}).values()) - len(replayed)
    if missing:
        raise ValueError(f"{missing} replayed decisions do not match the {split} bank or prices")
    return rows
