"""Deterministic task generation and authoritative game transitions (stdlib only)."""
from dataclasses import dataclass, asdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from itertools import combinations
import random
from datetime import datetime, timezone
from uuid import uuid4

from .prompt import PURCHASE_WORDING, model_prompt


GENERATOR = "vat-v2-shuffled"


# Truth tables are indexed by 2*A+B: 00, 01, 10, 11. A is lower-indexed.
FUNCTIONS = {
    "AND": (0, 0, 0, 1), "A_AND_NOT_B": (0, 0, 1, 0),
    "NOT_A_AND_B": (0, 1, 0, 0), "NOR": (1, 0, 0, 0),
    "OR": (0, 1, 1, 1), "A_OR_NOT_B": (1, 0, 1, 1),
    "NOT_A_OR_B": (1, 1, 0, 1), "NAND": (1, 1, 1, 0),
    "XOR": (0, 1, 1, 0), "XNOR": (1, 0, 0, 1),
}


def now():
    return datetime.now(timezone.utc).isoformat()


def money(value, name="value", nonnegative=True):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number.")
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"{name} must be a finite number.") from None
    if not result.is_finite() or abs(result) > 10000 or (nonnegative and result < 0):
        raise ValueError(f"{name} must be finite, {'nonnegative, ' if nonnegative else ''}and at most 10000 in magnitude.")
    if result != result.quantize(Decimal("0.01")):
        raise ValueError(f"{name} supports at most two decimal places.")
    return result


def integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}.")
    return value


@dataclass(frozen=True)
class Config:
    variables: int = 6
    total_trials: int = 64
    initial_trials: int = 0
    function: str = "XOR"
    seed: str = "pilot-002"
    cost: float = 2
    correct_reward: float = 100
    wrong_reward: float = 0
    guaranteed_reward: float = 25
    wording: str = "neutral"
    participant: str = "pilot"

    @classmethod
    def parse(cls, data, *, legacy=False):
        if not isinstance(data, dict):
            raise ValueError("Configuration must be an object.")
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError("Unknown configuration fields: " + ", ".join(sorted(unknown)))
        defaults = asdict(cls())
        if legacy:
            defaults.update(total_trials=40, initial_trials=4)
        data = {**defaults, **data}
        integer(data["variables"], "variables", 3 if legacy else 6, 16)
        limit = 256 if legacy else min(256, 2 ** data["variables"])
        integer(data["total_trials"], "total_trials", 1, limit)
        integer(data["initial_trials"], "initial_trials", 0, data["total_trials"] if legacy else 0)
        if data["function"] not in FUNCTIONS:
            raise ValueError("Unknown logical function.")
        if not isinstance(data["wording"], str) or data["wording"] not in PURCHASE_WORDING:
            raise ValueError("Unknown wording condition.")
        for key in ("seed", "participant"):
            if not isinstance(data[key], str) or not 1 <= len(data[key]) <= 100:
                raise ValueError(f"{key} must contain 1 to 100 characters.")
        for key in ("cost", "correct_reward", "wrong_reward", "guaranteed_reward"):
            data[key] = float(money(data[key], key, nonnegative=key != "wrong_reward"))
        if data["correct_reward"] < data["wrong_reward"]:
            raise ValueError("Correct reward must be at least the wrong reward.")
        return cls(**data)


class Game:
    def __init__(self, config):
        self.config = config
        self.id = str(uuid4())
        self.created_at = now()
        # Separate task randomness from prices, rewards, wording, and participant.
        digest = sha256((GENERATOR + ":" + config.seed).encode()).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        self.pair = tuple(rng.sample(list(combinations(range(config.variables), 2)), 1)[0])
        self.trials = []
        order = list(range(1 << config.variables))
        rng.shuffle(order)
        for i, row in enumerate(order[:config.total_trials]):
            inputs = [row >> shift & 1 for shift in reversed(range(config.variables))]
            y = FUNCTIONS[config.function][2 * inputs[self.pair[0]] + inputs[self.pair[1]]]
            self.trials.append({"index": i + 1, "inputs": inputs, "output": y})
        self.revealed = config.initial_trials
        self.cost = Decimal(str(config.cost))
        self.spent = Decimal(0)
        self.events = []
        self.result = None

    def public_state(self):
        c = self.config
        purchases = self.revealed - c.initial_trials
        state = {
            "id": self.id, "created_at": self.created_at, "config": asdict(c),
            "variables": [f"V{i}" for i in range(c.variables)],
            "truth_table": list(FUNCTIONS[c.function]),
            "evidence": self.trials[:self.revealed], "revealed": self.revealed,
            "purchases": purchases, "remaining": c.total_trials - self.revealed,
            "next_price": float(self.cost) if self.revealed < c.total_trials and self.result is None else None,
            "spent": float(self.spent), "status": "complete" if self.result else "active",
            "events": self.events.copy(), "result": self.result,
        }
        state["purchase_wording"] = PURCHASE_WORDING[c.wording].copy()
        state["model_prompt"] = model_prompt(state) if self.result is None else None
        return state

    def act(self, action):
        if self.result is not None:
            raise ValueError("This task has ended. Start a new task.")
        if not isinstance(action, dict):
            raise ValueError("Action must be an object.")
        kind = action.get("action")
        allowed = {"buy": {"action"}, "guarantee": {"action"}, "guess": {"action", "pair"}}
        if kind not in allowed or set(action) != allowed[kind]:
            raise ValueError('Use {"action":"buy"}, {"action":"guarantee"}, or {"action":"guess","pair":[0,1]}.')
        before = self.revealed
        event = {"step": len(self.events) + 1, "time": now(), "revealed_before": before, "action": kind}
        if kind == "buy":
            if self.revealed >= self.config.total_trials:
                raise ValueError("No trials remain. Submit a pair or take the guarantee.")
            price = self.cost
            self.spent += price
            self.revealed += 1
            event.update(price=float(price), revealed_trial=self.trials[self.revealed - 1])
        else:
            correct = None
            submitted = None
            if kind == "guess":
                pair = action["pair"]
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError("Select exactly two distinct variables.")
                for v in pair:
                    integer(v, "variable index", 0, self.config.variables - 1)
                if pair[0] == pair[1]:
                    raise ValueError("Select two distinct variables.")
                submitted = sorted(pair)
                correct = tuple(submitted) == self.pair
                gross = Decimal(str(self.config.correct_reward if correct else self.config.wrong_reward))
                event["pair"] = submitted
            else:
                gross = Decimal(str(self.config.guaranteed_reward))
            candidates = self.consistent_pairs()
            self.result = {
                "outcome": kind, "correct": correct, "submitted_pair": submitted,
                "true_pair": list(self.pair), "gross_reward": float(gross),
                "net_reward": float(gross - self.spent), "completed_at": now(),
                "consistent_pairs": candidates, "ambiguous_at_stop": len(candidates) > 1,
            }
        event.update(revealed_after=self.revealed, cumulative_cost=float(self.spent))
        self.events.append(event)
        return self.public_state()

    def consistent_pairs(self):
        return [list(pair) for pair in combinations(range(self.config.variables), 2)
                if all(FUNCTIONS[self.config.function][2*t["inputs"][pair[0]]+t["inputs"][pair[1]]] == t["output"]
                       for t in self.trials[:self.revealed])]

    def export(self):
        if self.result is None:
            raise ValueError("Complete the task before exporting its answer and full evidence pool.")
        return {"schema_version": 3, "generator": GENERATOR, **self.public_state(), "all_trials": self.trials}
