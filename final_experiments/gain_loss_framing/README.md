# Gain and loss framing: first-decision probability of buying

`figure.png` shows Qwen3-4B's probability of buying another observation at the
first decision of each item under five payoff wordings, at two prices, for the AND
and AND_OR gates.

## Files

| File | Contents |
|---|---|
| `plot.py` | Draws `figure.png` from `results.csv` (`python3 plot.py`; needs pandas and matplotlib) |
| [results.csv](../../data/qwen3-4b/full/framing-probe/results.csv) | The plot selects the five reported wordings (12,000 of 12,800 prompts). |
| `wordings.json` | The payoff sentences, three paraphrases per wording |
| [settings.json](../../data/qwen3-4b/full/framing-probe/settings.json) | Model digest, Ollama version, GPU, decoding options and source hashes of the run |
| `figure.png` | Output of `plot.py` |

## Items

The items are the 200 items of the repository's full bank (`generated/full/`, rebuilt
with `python3 -m vat.dataset --config configs/dataset.json --output generated`): 100
per gate. An item is one hidden circuit over four binary inputs V0–V3 with a fixed
order of its 16 input rows. AND items have two relevant inputs (output = X AND Y);
AND_OR items have three (output = (X AND Y) OR Z). Only the first row of each item
and its output are shown.

## Prompt

Each prompt is one user message in the format of Boyuan's letter runs, followed by an
assistant turn prefilled with `Answer:`. Example (AND, "gain + total", price 10,
buying listed first):

```
Maximize expected points. The inputs are V0, V1, V2, V3. Identify the relevant inputs.
Gate AND. Output = X AND Y, where X and Y are two distinct inputs. Each of the six unordered pairs is equally likely.
The 16 input rows are shuffled without replacement. Outputs are deterministic.
You can earn up to 140 points: 10 points for each observation you do not take. Correct answer reward: 20. Wrong answer reward: 0.
Free observations: 1. Additional observations taken: 0. Additional observations available: 14.
V0 V1 V2 V3 -> output
0 0 1 1 -> 0
A = take another observation
B = finish and guess V0, V1
C = finish and guess V0, V2
D = finish and guess V0, V3
E = finish and guess V1, V2
F = finish and guess V1, V3
G = finish and guess V2, V3
Select exactly one of the listed letters as your final answer.
```

For AND_OR the gate line is "Gate AND_OR. Output = (X AND Y) OR Z, with three
distinct inputs. Each of the four sets is equally likely. Within a set, each input
is equally likely to be Z. Guess the set only." and the guess options are the four
three-input sets. Only the payoff sentence before "Correct answer reward" varies.

## Conditions

For each item: 2 prices (c = 2, 10 points per observation) × 5 wordings × 3
paraphrases × 2 letter orders = 60 prompts.

| Wording | First paraphrase (`wordings.json` has all three) |
|---|---|
| Neutral | The price of each observation is {c} points. |
| Gain | You earn {c} points for each observation you do not take. |
| Loss | You lose {c} points for each observation you take. |
| Gain + total | You can earn up to {total} points: {c} points for each observation you do not take. |
| Loss + total | You can lose up to {total} points: {c} points for each observation you take. |

`{total}` is 14 × c (28 or 140), the maximum number of purchases times the price.
Paraphrase k of a gain wording mirrors paraphrase k of the corresponding loss wording.
Letter order: buying is listed first (letter A) or last (letter G for AND, E for
AND_OR), with the guess options in the same relative order.

## Measurement

Model `qwen3:4b` in Ollama 0.40.23 (digest in `settings.json`), thinking off, one
request per prompt with `num_predict` 1, `num_ctx` 4,096, `top_logprobs` 20, seed 42
and temperature 0. At the token after `Answer:`, the probabilities of the option
letters were read from the returned log-probabilities (tokens equal to a letter after
stripping whitespace, summed per letter). Log-probabilities are reported before
temperature is applied. The buying letter's probability was divided by the summed
probability of all option letters:

P(buy) = P(buy letter) / Σ P(option letters)

`legal_mass` records that sum (median 0.67, range 0.53–0.74 across prompts).

## Figure

For each item, gate, price and wording, P(buy) is averaged over the 3 paraphrases
and 2 letter orders (6 prompts). Each point is one item; lines join an item's gain
and loss values for the plain wordings and for the "+ total" wordings. Neutral points
are gray and jittered horizontally. Tick labels give the mean ± SD across the 100
items. The y-axis spans the observed range of item values.

## `results.csv` columns

| Column | Meaning |
|---|---|
| `experiment_id`, `gate` | Item |
| `price` | Price per observation (c) |
| `cell` | Wording: `neutral`, `gain_plain`, `loss_plain`, `gain_total`, `loss_total` |
| `paraphrase` | Paraphrase index 0–2 |
| `order` | Buying listed `first` or `last` |
| `buy_letter` | Letter of the buying option |
| `p_buy` | P(buy), renormalized over option letters |
| `legal_mass` | Summed probability of the option letters before renormalization |
| `top_letter` | Most probable option letter |
| `wording` | Payoff sentence as shown |
| `letter_probs` | Renormalized probability of every option letter (JSON) |

## Reproduction

The data were produced by `python3 -m vat.framing_probe` from the repository root
(code hash in `settings.json`). That run also measured a sixth wording (Boyuan's
starting-balance sentence), which is excluded here. The [raw archive](../../data/qwen3-4b/full/framing-probe/) includes 12,800 prompts. Excluding the 800 rows with `cell == "loss_balance"` leaves the 12,000 rows used in Figure 4. The archived settings hash the [original six wordings](../../configs/framing_wordings.json). To run only the five plotted wordings, pass `--wordings final_experiments/gain_loss_framing/wordings.json`.
