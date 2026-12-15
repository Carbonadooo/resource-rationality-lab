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

## Offline two-gate dataset

Generate the lead's noiseless design with the standard library.

```sh
python -m vat.dataset --config configs/dataset.json --output generated/two-gate
python -m unittest discover -s tests -v
node --check vat/web/app.js
```

The default produces 100 unresolved trials per gate and 1,000 runs. Each trial is reused
across one neutral condition at cost 0 and gain/loss conditions at costs 2 and 10.
There is no noise or preview of future outcomes. The manifest includes future input vectors
so the oracle can evaluate the fixed sequence. The environment can reveal each output on purchase.

### Design assumptions

Four binary variables have six possible AND pairs. For `and_or`, the function is
`(Xa AND Xb) OR Xz`, with 12 distinct functions and four possible relevant-variable sets.
Answers are unordered sets of two or three indices. Functions have a uniform prior.
Inputs are a seeded shuffle of the 16 binary vectors, sampled without replacement within
a trial. Trials resolved to one answer set after the initial observations are rejected.
Different functions with the same relevant set count as the same answer.

`reward_correct`, `reward_wrong`, `initial_observations`, `max_purchases`, `costs`,
`trials_per_gate`, and `seed` are configurable. Wrong reward is a signed payoff.
The defaults use 20 correct, 0 wrong, one initial observation and eight available purchases.
The three prompt templates are configurable strings in the JSON file. Gain pays c for each
unused purchase. Loss starts at M*c and deducts c per purchase. Both yield the same total
payoff, answer reward + M*c - c*number_purchased. Neutral uses zero cost and no endowment.
Templates must preserve this equivalence if edited.

### Oracle and files

The oracle enumerates consistent underlying functions after every possible observed prefix.
It aggregates their probabilities by answer set. EU(stop) is the best answer's expected
reward. EU(observe) is minus the cost plus expected optimal continuation value. Ties favor
stopping, then the lexicographically first best answer. EIG is the expected reduction
in answer-set entropy in bits. All EU values exclude sunk costs and the framing endowment.
At the purchase limit, EU(observe) and EIG are null.

- `manifest.json` contains trial IDs, gates, initial input/output observations and future inputs.
- `answer_key.json` is private and contains the function catalog, hidden functions, answer sets and future outputs.
- `schedule.json` contains shuffled runs and formatted framing prompts.
- `oracle_private.json` contains decision trees for each trial and cost, including outcome prefixes, both EUs, EIG, optimal action and the realized optimal path. Trees include hypothetical continuations after stopping.
- `summary.json` contains configuration, rejection counts and mean optimal purchases.

The mean optimal purchases table averages posterior-expected purchases across sampled initial
states and future input sequences. The summary also reports realized purchases using the sampled
hidden functions. For seed `vat-lead-001`, reward 20/0 and the default budget, expected means
for costs 0, 2, 10 are 4.3467, 3.7380, 0 for AND and 4.9479, 2.3371, 0 for AND_OR.
The test pins these generated values. No external reference table was supplied.

Keep the answer key and oracle trees private. Never include future outputs or hidden functions
in prompts or active API responses. Generated files are gitignored. The existing engine and
server are unchanged.
