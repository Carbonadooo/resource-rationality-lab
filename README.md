# Resource Rationality Lab

This **Human and Machine Learning** course project studies how the price of evidence affects a large language model’s decision to buy another observation, guess which two variables determine the output, or stop for a fixed payoff. We also test whether changes in prompt wording or task-irrelevant context affect that choice when the evidence, price, and payoffs stay the same.

## Local Qwen3-4B

See [setup and commands](docs/qwen.md) to run Qwen on the web game or test the four-variable sequencing adapter. The sequencing examples use synthetic inputs. They score the relevant set for 20 or 0 points, deduct each purchase, and use a uniform prior over pairs or triples. The model chooses the highest-scoring legal letter, optionally after bounded thinking.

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

- [x] Automate a full web game with local Qwen3-4B.
