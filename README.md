# Resource Rationality Lab

This **Human and Machine Learning** course project studies how the price of evidence affects a large language model’s decision to buy another observation, guess which two variables determine the output, or stop for a fixed payoff. We also test whether changes in prompt wording or task-irrelevant context affect that choice when the evidence, price, and payoffs stay the same.

## Run locally

Install Python 3.10 or newer and Git, then run these commands in a terminal.

```sh
git clone https://github.com/Carbonadooo/resource-rationality-lab.git
cd resource-rationality-lab
```

| Platform | Start the game |
| --- | --- |
| Windows | `py -3 -m vat` |
| Ubuntu / macOS | `python3 -m vat` |

Keep the terminal open and visit [http://127.0.0.1:8766](http://127.0.0.1:8766) in your browser.

## How to play

1. Open **Task settings** and click **Start task** to play with the defaults.
2. Read the rule above the evidence table. Each row shows the inputs and the resulting Y. Look for a pair of variables that produces the observed Y under that rule.
3. Start with an empty evidence table. You can buy the first or next row at the displayed fixed price, select two variables and submit your guess, or choose **Stop & take** for the displayed score.

**Final score** = payoff for a correct guess, incorrect guess, or stopping − total spent on evidence.

To play with a language model, use **Copy prompt** in **Model interface**, send the prompt to the model, then paste its JSON reply and click **Apply action**. Repeat if the model buys evidence.

## Sequential VAT notebook

`notebooks/VAT-sequencing.ipynb` generates 100 distinct orderings of all 16 binary inputs for four variables using seed 42. Each ordering contains each input once. The seed and generation parameters determine the sequences independently of payoffs, wording, and participant IDs.

The analysis uses a noiseless AND circuit with a uniform prior over the six hidden pairs. It reports posterior confidence, entropy in bits, and expected entropy reduction averaged uniformly over the unused inputs. Its worked example compares the expected information gain from one more observation, valued in utility units, with the observation cost. It also reports a running score.

## Connect a model

Start the local server, then call the function below from your model client. Supply a `call_model(prompt)` function that sends the text to your provider and returns the raw JSON reply as a string. Each active state contains the exact text shown by **Copy prompt** in `model_prompt`, including all evidence revealed so far.

```python
import json
from urllib.request import Request, urlopen

def post(path, body):
    request = Request("http://127.0.0.1:8766" + path, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request) as response:
        return json.load(response)

def play(call_model, config):
    state = post("/api/new", config)
    while state["status"] == "active":
        move = json.loads(call_model(state["model_prompt"]))
        state = post("/api/action", {"id": state["id"], "move": move})
    return state["id"], state["result"]["net_reward"]

# Example: play(call_model, {"participant": "model-name", "seed": "pilot-002",
#                            "cost": 2, "wording": "neutral"})
```

Valid replies are `{"action":"buy"}`, `{"action":"guess","pair":[0,3]}`, and `{"action":"guarantee"}`. A completed game is saved to `logs/<task-id>.json`. For paired runs, reuse the seed and task settings and change one condition at a time: `cost`, or `wording` (`neutral` / `investment`).

## Bayesian baseline

Run `python3 -m vat.oracle logs/<task-id>.json` on a completed web game (Windows: `py -3 -m vat.oracle logs/<task-id>.json`). Replace `<task-id>` with the saved filename's ID. For each decision, the report gives the pair probabilities, expected points for each action from that step onward, and points lost relative to the best action.

New games use 6–16 variables. The default shuffles all 64 six-bit rows. Each purchase reveals one distinct row from the hidden order. A shorter pool uses the first rows of the same shuffle. The hidden pair is uniform over all pairs and the function is known.

Use `--opening` in place of the filename to evaluate the default game before the first purchase. The exact policy compares guessing, stopping, and buying under uniform sampling without replacement. Larger tasks with many plausible pairs can take substantially longer. Earlier fixed-price logs are scored under their original sampling rules.

## TODO

- [ ] Automate LLM API calls so a model can play a full game from the initial observations to its final decision.

## Notebook format and matched VAT dataset

The offline study uses four switches. AND puzzles ask for the two real switches,
and AND_OR puzzles ask for all three real switches. Generate the matched
puzzles and verify the project from the repository root.

```sh
python -m vat.dataset --config configs/dataset.json --output generated
python -m unittest discover -s tests -v
node --check vat/web/app.js
```

The command writes separate `generated/pilot/` and `generated/full/` datasets. Defaults are
10 and 100 distinct input orderings per set. For each ordering, both gates share the same
16-vector permutation. Three costs yield five conditions per gate and experiment: neutral
at cost 0, gain and loss framing at costs 2 and 10. This gives 1000 full runs and 100 pilot
runs. All run parameters stay outside the base experiment sequence.

### Evidence and circuit assignment

The main design offers one free observation and 14 optional purchases. For the
noiseless four-switch task, different AND answers can agree on at most 12 of the
16 input rows. Different AND_OR answers can agree on at most 14. The fifteenth
observation therefore guarantees a unique causal switch set in either gate.
No one is required to buy all 14 observations.

Input order remains a uniform permutation without replacement (full seed 42,
pilot seed 8675309). A separate seeded schedule shuffles complete circuit cycles
and a randomly relabeled remainder across all orderings. This gives 16 or 17
instances per AND answer, 25 per AND_OR answer, and 8 or 9 per AND_OR circuit
in the 100-item bank. Each switch appears in 50 AND answers and takes the OR
role 25 times. Balance applies before optional exclusions. A schedule depends
on the gate, seed and bank size. Price, reward, wording and participant identity
never enter either draw. Use a fresh decision context per puzzle. The planners
use a uniform marginal circuit prior and do not track past answers across a bank.

Both gates use `generalized_analyze`. For AND, tests verify its records match the notebook helper.
Records retain `observations_seen`, `beliefs`, `confidence`, `entropy_bits`, and
`expected_next_gain_bits`. Belief dictionaries retain zero-probability hypotheses.
For AND_OR, these fields describe beliefs over the four possible answer sets, while the
`*_function` fields describe beliefs and information gain over the 12 underlying functions.
`eu_continue` uses the configured lambda mode, `eu_continue_scaled` always uses
reward_correct / log2(answer-set count), and `eu_stop` is zero.

The separate multi-step oracle knows the future input order. It starts after the initial observations and considers
at most the configured purchase cap. Its tree reports EU(observe), EU(stop), and optimal
action for every reachable observation prefix. Each node also records `expected_purchases`
under its optimal continuation. `resolved_at_n0` flags experiments where
the relevant-variable answer is already determined. They remain by default. Set
`exclude_resolved_at_n0` to filter them from both gates when either gate is resolved.

For each set, `manifest.json` has public experiment inputs and initially revealed
observations. `answer_key.json` privately stores hidden functions and full outputs.
`runs.json` contains per-run cost, framing, reward settings, lambda, initial count, cap,
and formatted payoff text. `analysis.json` preserves the notebook's per-observation records
and adds fixed and reward-scaled lambda EU fields. `optimal_oracle.json` stores private multi-step trees.
`metadata.json` stores seed and configuration. See [generated data field guide](docs/generated-data.md)
for every field and a harness loader example.

The default reward is 20 correct and 0 wrong. Gain and loss prompts have identical
payoffs for each number of observations taken. At cost c and cap M both yield
answer reward + M*c − c*n. Only the initial outputs appear in the public manifest.
The engine and server remain unchanged. Run with `--summary` to print optimal purchase means
and resolved trial counts.

## Offline stopping baselines

Run [baseline-heuristics.ipynb](notebooks/baseline-heuristics.ipynb) with Python,
pandas and Matplotlib. The offline sweep uses 0, 0.5, 1, 2, 3, 5
and 10 points per purchase without duplicating gain and loss variants.
The generated study conditions remain 0, 2 and 10. With the 14-purchase cap
the corresponding paid loss endowments or maximum gain bonuses are 28 and
140 points. A separate full-information control forces all 16 rows at zero cost.

The baseline planner sees only revealed evidence and averages over remaining
inputs without replacement. It aggregates circuit probability by causal switch
set. Myopic compares the expected reward for guessing now with the expected
reward for guessing after one more observation, minus its cost. It repeats
that comparison after every purchase. Optimal plans through the cap.
Both stop on utility ties. Scaled EIG values a bit at the answer
reward difference divided by log2 of the number of answer sets. Confidence
and stop EU refer to the best answer given that prefix, excluding sunk costs.

For MAP policies, `credit` is 1 divided by the number of tied best answers
if the truth is among them, otherwise zero. A uniform blind guess receives
chance credit. External agents receive their actual binary result. The primary
score `expected_net` uses this credit times the reward difference, plus the
wrong-answer reward, minus cost times purchases. This removes the framing
endowment. The separate `guess`, `correct` and `net` fields preserve a single
realization, with seeded uniform tie draws shared across prices and policies
at the same prefix. Use actual outcomes for human and model submissions.

Regret adds the conditional expected loss of each decision along the observed
path. Each buy or stop is compared with the optimal action at that state.
The inference component is the reward difference times the gap between
MAP confidence and the probability of the submitted answer. This is distinct
from subtracting realized scores on a finite sample. Report accuracy, net
points, regret and mean purchases by gate. Keep medians descriptive and use
mean purchases for the supplementary Pareto comparison at each price.

### Early stopping after two uninformative observations

The Early stop baseline compares the full probability distribution over real
switch sets before and after each revealed observation. An unchanged distribution
increments a counter. Any change resets it, even if the most likely answer
retains the same probability. The free first observation counts against the
uniform-circuit prior. For AND_OR, several circuits can imply the same switch
set, so learning only about circuit roles need not change the answer odds.

Submit a MAP answer after two consecutive unchanged observations, as soon
as the answer becomes certain, or at the purchase cap, whichever comes first.
This rule ignores price and has no fitted confidence floor. It measures
recent evidence. Zero EIG instead asks whether the next observation is
expected to be informative. The fixed confidence thresholds remain separate.

### Evidence diagnostics

The [dataset tests](tests/test_dataset.py) verify the solvability bound
and the first purchase count that identifies a unique answer on every
pilot and full puzzle. Difficulty is zero if the initial evidence solves it. Analyze natural frequencies in bands of 0, 1–2, 3–5, 6–8 and 9–14 without
selecting tasks on difficulty. Separate reaching the cap from still having
multiple answers there. Difficulty and initial evidence labels are private
diagnostics and never enter decisions or prompts. On the balanced pilot the
myopic and optimal policies differ on 9 of 10 AND items at cost 3 and 7 of 10
AND_OR items at cost 2. They agree at costs 5 and 10 in both gates.
