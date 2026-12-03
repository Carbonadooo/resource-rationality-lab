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
3. The first observations are free. You can buy another row at the displayed fixed price, select two variables and submit your guess, or choose **Stop & take** for the displayed score.

**Final score** = payoff for a correct guess, incorrect guess, or stopping − total spent on evidence.

To play with a language model, use **Copy prompt** in **Model interface**, send the prompt to the model, then paste its JSON reply and click **Apply action**. Repeat if the model buys evidence.

## Sequential VAT notebook

`notebooks/VAT-sequencing.ipynb` generates 100 distinct orderings of all 16 binary inputs for four variables using seed 42. Each ordering contains each input once. The seed and generation parameters determine the sequences independently of payoffs, wording, and participant IDs.

The analysis uses a noiseless AND circuit with a uniform prior over the six hidden pairs. It reports posterior confidence, entropy in bits, and expected entropy reduction averaged uniformly over the unused inputs. The notebook analyzes the full sequence without observation costs, game scoring, or a stopping policy.

## DQN example notebook

`notebooks/mlp-example.ipynb` uses PyTorch to train a small DQN on 600 unique orderings of the four-variable AND task and evaluates it on 200 disjoint orderings. The seeded generator creates orderings independently of the bank and observation cost. A separate seeded draw assigns a hidden pair to each ordering.

The example starts with a bank of 16 and charges 1 per observation. Purchases reduce the bank and give zero immediate reward. A guess ends the experiment and pays the remaining bank if correct or zero otherwise. Training uses a discount factor of 1 and excludes unavailable purchases from action selection and next-state targets.

## TODO

- [ ] Implement a Bayesian policy that maximizes expected net score and use it as a baseline for comparing model decisions.
- [ ] Automate LLM API calls so a model can play a full game from the initial observations to its final decision.
