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

The analysis uses a noiseless AND circuit with a uniform prior over the six hidden pairs. It reports posterior confidence, entropy in bits, and expected entropy reduction averaged uniformly over the unused inputs. The notebook analyzes the full sequence without observation costs, game scoring, or a stopping policy.

## DQN example notebook

`notebooks/mlp-example.ipynb` uses PyTorch to train a small DQN on 600 unique orderings of the four-variable AND task and evaluates it on 200 disjoint orderings. The seeded generator creates orderings independently of the bank and observation cost. A separate seeded draw assigns a hidden pair to each ordering.

The example starts with a bank of 16 and charges 1 per observation. Purchases reduce the bank and give zero immediate reward. A guess ends the experiment and pays the remaining bank if correct or zero otherwise. Training uses a discount factor of 1 and excludes unavailable purchases from action selection and next-state targets.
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

The notebook sequencing helper on `dev_ethan` defines full experiment orderings and the
myopic analysis fields. Run the lead's matched gate and framing conditions over these same
orderings with:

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

The notebook helper file is copied unchanged from `origin/dev_ethan`. Both gates use
`generalized_analyze`. For AND, tests verify its records match the notebook helper.
Records retain `observations_seen`, `beliefs`, `confidence`, `entropy_bits`, and
`expected_next_gain_bits`. Belief dictionaries retain zero-probability hypotheses.
For AND_OR, these fields describe beliefs over the four possible answer sets, while the
`*_function` fields describe beliefs and information gain over the 12 underlying functions.
`eu_continue` uses the configured lambda mode, `eu_continue_scaled` always uses
reward_correct / log2(answer-set count), and `eu_stop` is zero.

The separate multi-step oracle starts after configured initial observations and considers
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
