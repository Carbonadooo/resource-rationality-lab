# Thinking and stopping: Qwen3.5-9B with thinking in the purchase task

This folder summarizes three Qwen3.5-9B thinking runs by Shaoyu
(branch `dev_shaoyu_qwen35`, commit `d4aa132`). Each run played 100 games. The
tables compare, separately for decisions whose thinking finished and decisions whose
thinking reached the limit: where the model stopped to guess, and how certain the
revealed evidence was at that point.

## Files

| File | Contents |
|---|---|
| `make_data.py` | Rebuilds `decisions.csv` and the settings files from the archives on `dev_shaoyu_qwen35` (run from the repository root after `git fetch origin`) |
| `decisions.csv` | One row per decision (579: 150 + 200 + 229) |
| `summarize.py` | Writes `tables.md` from `decisions.csv` (`python3 summarize.py`; needs pandas) |
| `tables.md` | The two tables below |
| `settings-T1.0.json`, `settings-A.json`, `settings-B.json` | Settings recorded by each run |

The prompts, reasoning text and replies stay in the source archives
(`results/qwen35-9b/qwen35-thinking100*.zip`, files `turns.csv` and `games.csv`).

## Games

The items come from the repository's full bank (`generated/full/`). An item is one
hidden circuit over four binary switches with a fixed order of its 16 input rows. AND
items have two active switches (Y = Xa AND Xb); AND_OR items have three
(Y = (Xa AND Xb) OR Xz). Each run plays 100 games: one of the ten gate × price ×
framing conditions per input ordering, with 10 games per gate and condition (prices
0, 2 and 10; neutral wording at price 0, gain and loss wording at 2 and 10). One row is
free. Before each decision the model may buy the next row in the item's order, up to
14 purchases, or guess. A correct set earns 20 points, a wrong set 0. All three runs
use the same 100 games. The games were chosen with seed 42.

## Prompt

Each decision is a fresh single-message prompt. Example (AND, gain wording, price 2,
after one purchase):

```
Maximize expected points. Four binary switches are numbered 0 through 3. Y = Xa AND Xb. Identify the two active switches. The active indices are distinct. All possible circuits are equally likely. Outputs are exact. Input rows are drawn uniformly without replacement.
You earn 2 points for each observation you do not take, with at most 14 observations available after the initial evidence. Correct answer reward: 20. Wrong answer reward: 0.
Free initial rows: 1. Purchased: 1. Remaining purchases: 13.
X0 X1 X2 X3 | Y
0 0 0 0 | 0
1 0 0 0 | 0
Choose "buy" to reveal one more row, or guess now. A guess ends the task. Explain your decision using the visible evidence and point values. On the last line, write only a JSON object with one key "action". For a guess, use the word "guess" followed by the 2 active indices in ascending order, separated by spaces.
Legal values for action: buy, guess 0 1, guess 0 2, guess 0 3, guess 1 2, guess 1 3, guess 2 3.
```

## Model and decoding

`unsloth/Qwen3.5-9B-GGUF` (Q5_K_M, revision `3885219b…`) on a llama.cpp server, thinking
on. Each decision allowed 16,384 generated tokens: up to 14,336 for thinking, then a
JSON action restricted by a grammar to the legal values. The model chose the action
after its thinking ended or after the thinking reached 14,336 tokens. No script chose
an action. Shared options: seed 42, top_p 0.95, top_k 20, min_p 0, repeat penalty 1.0,
context 17,408 tokens.

| Run | Temperature | Presence penalty | Hardware |
|---|---|---|---|
| T = 1.0 | 1.0 | 1.5 | RTX 5070 Ti Laptop GPU |
| A | 0.6 | 1.5 | RTX 5070 Ti Laptop GPU and NVIDIA B200 |
| B | 0.6 | 0 | RTX 5070 Ti Laptop GPU, RTX 5080, NVIDIA B200 and Tesla T4 |

For runs A and B, 20 of the 100 games (`subset` = `pilot20`) were played before these
settings were chosen. The other 80 (`new80`) were added afterwards.

## Measures

All measures come from Shaoyu's per-decision records (`turns.csv`), except `correct`,
which compares a guess with the true set in `games.csv`.

| Measure | Definition |
|---|---|
| Thinking finished / hit limit | `thinking_capped`: the thinking reached 14,336 tokens before the model closed it |
| Purchases at guess | Rows bought before the guessing decision (`seen` − 1) |
| p* | `best_guess_probability`: posterior probability of the most probable answer set given the rows seen, with every circuit consistent with those rows equally likely and probabilities summed by answer set. p* = 1 means only one answer remains. |
| Guesses correct | The guessed set equals the true set |
| Guesses where DP policy buys | `early_stop`: share of guesses at which buying had strictly higher expected net points than guessing, under the repository's finite-horizon dynamic-programming planner (`vat/generate-baselines.py`). The planner assumes uniformly random remaining rows and optimal later play, and excludes points already spent. |
| Thinking tokens | Thinking tokens generated in the decision |

A decision is one buy-or-guess choice; a guess ends its game. Counts are decisions or
guesses, as labeled, not games.

## Results

### Decisions by whether thinking finished

| Run | Thinking | Decisions | Buys / guesses | Guesses correct | Purchases at guess, median (mean) | p* at guess, median (mean) | Guesses at p* = 1 | Correct with p* < 1 | Guesses where DP policy buys | Median thinking tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| T = 1.0, presence 1.5 | finished | 15 | 5 / 10 | 10/10 | 2.5 (2.5) | 1.00 (0.97) | 9/10 | 1/1 | 10% | 9,660 |
| T = 1.0, presence 1.5 | hit limit | 135 | 45 / 90 | 17/90 | 0 (0.3) | 0.33 (0.31) | 0/90 | 17/90 | 46% | 14,336 |
| A: T = 0.6, presence 1.5 | finished | 55 | 35 / 20 | 18/20 | 2.5 (2.9) | 1.00 (0.93) | 18/20 | 0/2 | 0% | 11,763 |
| A: T = 0.6, presence 1.5 | hit limit | 145 | 65 / 80 | 16/80 | 0 (0.5) | 0.33 (0.32) | 0/80 | 16/80 | 41% | 14,336 |
| B: T = 0.6, presence 0 | finished | 73 | 41 / 32 | 25/32 | 1.5 (2.5) | 1.00 (0.78) | 22/32 | 3/10 | 3% | 11,372 |
| B: T = 0.6, presence 0 | hit limit | 156 | 88 / 68 | 23/68 | 0 (0.7) | 0.33 (0.36) | 3/68 | 20/65 | 40% | 14,336 |

### Guesses by price (finished \| hit limit; guesses · median purchases · median p*)

| Run | Price 0 | Price 2 | Price 10 |
|---|---|---|---|
| T = 1.0, presence 1.5 | 7 · 4 · 1.00 \| 13 · 1 · 0.38 | 2 · 1 · 1.00 \| 38 · 0 · 0.33 | 1 · 0 · 1.00 \| 39 · 0 · 0.33 |
| A: T = 0.6, presence 1.5 | 12 · 3.5 · 1.00 \| 8 · 2 · 0.50 | 5 · 2 · 1.00 \| 35 · 0 · 0.33 | 3 · 0 · 0.33 \| 37 · 0 · 0.25 |
| B: T = 0.6, presence 0 | 13 · 4 · 1.00 \| 7 · 3 · 0.67 | 10 · 2 · 1.00 \| 30 · 0 · 0.33 | 9 · 0 · 0.33 \| 31 · 0 · 0.25 |

### Notes

- Whether thinking finished was not assigned; it is observed, and it may depend on the
  evidence shown and on the price. Rows of the first table therefore differ in both.
- Chance accuracy for a uniform guess is 1/6 for AND and 1/4 for AND_OR. At a given
  state, a guess that picks a most probable answer is correct with probability p*.
- The three runs differ in temperature, presence penalty and hardware, and runs A and B
  include 20 games played before their settings were chosen.

## `decisions.csv` columns

| Column | Meaning |
|---|---|
| `run` | `T1.0`, `A` or `B` |
| `subset` | `pilot20` or `new80` for runs A and B; empty for T1.0 |
| `gpu` | GPU and driver used for the decision |
| `run_id`, `experiment_id`, `gate`, `cost`, `framing` | Game and condition |
| `step`, `seen`, `purchases` | Decision number, rows seen, rows bought before this decision |
| `action`, `is_guess`, `correct` | Chosen action; whether it is a guess; whether the guess is the true set (empty for purchases) |
| `best_guess_probability` | p* at the decision |
| `possible_answers`, `total_answers` | Answer sets still consistent with the rows, and all answer sets |
| `guess_consistent` | The guessed set is consistent with the rows seen |
| `early_stop`, `excess_buy`, `planner_action` | Planner comparison: guess when buying was strictly better; buy when guessing was strictly better; the planner's action |
| `thinking_tokens`, `thinking_capped`, `generated_tokens` | Thinking tokens, whether thinking reached the limit, all generated tokens |
