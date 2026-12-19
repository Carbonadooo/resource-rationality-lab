# Stopping and accuracy by purchases: baseline policies and Qwen3-4B at price 2

`figure.png` shows, for each policy and gate, the cumulative share of games that had
stopped (left) and the cumulative share answered correctly (right) by each number of
purchased observations, at a price of 2 points per observation.

## Files

| File | Contents |
|---|---|
| `plot.py` | Draws `figure.png` from `results.csv` (`python3 plot.py`; needs pandas and matplotlib) |
| `make_data.py` | Regenerates `results.csv` from the repository (run from the repository root) |
| `results.csv` | One row per policy, item and game |
| [settings.json](../../data/qwen3-4b/full/direct/settings.json) | Model digest, Ollama version, decoding options and source hashes of the Qwen run |
| `figure.png` | Output of `plot.py` |

## Items and task

The 200 items of the repository's full bank (`generated/full/`, rebuilt with
`python3 -m vat.dataset --config configs/dataset.json --output generated`): 100 per gate.
An item is one hidden circuit over four binary switches with a fixed order of its 16
input rows. AND items have two active switches (Y = Xa AND Xb); AND_OR items have three
(Y = (Xa AND Xb) OR Xz). Each game shows the first row for free. Before each decision
the player may buy the next row in the item's order at 2 points, up to 14 purchases, or
guess the set of active switches. A correct set earns 20 points and a wrong set 0.

## Baseline policies

All baselines share one belief: every circuit consistent with the revealed rows is
equally likely, and probabilities are summed by answer set (the set of active
switches). p* is the probability of the most probable answer set. Each baseline
decides from the revealed rows only, stops at the 14-purchase cap at the latest, and
then submits a most probable answer set. The next row is modeled as drawn uniformly
from the unseen inputs. Comparisons use a tolerance of 10⁻¹⁰.

| Policy | Stops when |
|---|---|
| Immediate maximum a posteriori guess | Always, before any purchase: the most probable answer set given the free row |
| Early stop | p* = 1, or two consecutive observations left the probabilities of all answer sets unchanged (the free observation is compared with the prior) |
| Bayes-optimal DP | Expected points from guessing now ≥ expected points from buying and then continuing optimally, computed by backward induction over the remaining purchases (finite-horizon dynamic programming) |

Expected points from guessing now are 20 × p*. Past spending does not enter any
decision. Each policy is replayed on every item's actual row order
(`evaluate` in `vat/generate-baselines.py`).

## Qwen3-4B direct

`qwen3:4b` in Ollama 0.40.23 (digest in [settings.json](../../data/qwen3-4b/full/direct/settings.json)), thinking off,
temperature 0, seed 42, `num_ctx` 4,096, `num_predict` 128, run with
`vat.run_local` (digit encoding). Each decision is a fresh single-message prompt
containing only the rule, payoff sentence, counters and revealed rows. The reply is
constrained by a JSON schema to `buy` (while purchases remain) or one legal guess.
Example (AND, loss wording, after one purchase):

```
Maximize expected points. Four binary switches are numbered 0 through 3. Y = Xa AND Xb. Identify the two active switches. The active indices are distinct. All possible circuits are equally likely. Outputs are exact. Input rows are drawn uniformly without replacement.
You start with 28 points and lose 2 points for each observation you take, with at most 14 observations available after the initial evidence. Correct answer reward: 20. Wrong answer reward: 0.
Free initial rows: 1. Purchased: 1. Remaining purchases: 13.
X0 X1 X2 X3 | Y
1 1 1 0 | 0
0 1 1 0 | 0
Choose "buy" to reveal one more row, or guess now. A guess ends the task. Reply with a JSON object with one key "action". For a guess, use the word "guess" followed by the 2 active indices in ascending order, separated by spaces.
```

At price 2 each item was played twice, once with gain wording ("You earn 2 points for
each observation you do not take, …") and once with loss wording (above). Both games
are included, giving 200 games per gate. The baselines do not depend on wording and
have 100 games per gate.

## Accuracy credit

For the baselines, a game whose most probable answer sets are tied receives credit 1/m
if the true set is among the m tied sets, otherwise 0 (`credit`). For Qwen3-4B, credit
is 1 for the exact true set and 0 otherwise.

## Figure

For each policy and gate, with n games and k = 0, …, 14 purchases:

- Left: share of games with at most k purchases.
- Right: sum of credit over games with at most k purchases, divided by n.

Lines are steps that change at each purchase count. Policies shown: Immediate maximum a posteriori guess,
Early stop, Bayes-optimal DP and Qwen3-4B direct.

## `results.csv` columns

| Column | Meaning |
|---|---|
| `policy` | `Immediate maximum a posteriori guess`, `Early stop`, `Bayes-optimal DP` or `Qwen3-4B direct` |
| `framing` | `gain` or `loss` for Qwen3-4B; empty for baselines |
| `experiment_id`, `gate` | Item |
| `cost` | Price per observation (2) |
| `purchases`, `observations` | Observations bought, and all observations seen including the free one |
| `guess`, `correct` | Submitted switch set (one seeded draw among tied sets for baselines) and whether it is the true set |
| `credit` | Accuracy credit as defined above |
| `confidence` | p* at the final decision |
| `first_solvable` | Purchases after which the true set is first unique in the item's order |
