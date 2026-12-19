# Full-information control: accuracy and thinking tokens

`figure.png` has two panels for the full-information control, in which all 16 rows
are shown and the model makes one guess. Left: accuracy of Qwen3-4B without thinking
(direct) and with thinking, for AND and AND_OR items. Right: the number of thinking
tokens generated before each thinking answer.

## Files

| File | Contents |
|---|---|
| `plot.py` | Draws `figure.png` from `results.csv` (`python3 plot.py`; needs pandas and matplotlib) |
| `results.csv` | Thinking: one row per scored answer (39) |
| `direct.csv` | Direct: one row per answer (200) |
| `settings-all16-think.json`, `settings-all16-think-v2.json`, `settings-all16-direct.json` | Model digest, Ollama version, GPU, decoding options and source hashes of each run |
| `figure.png` | Output of `plot.py` |

## Items

Thinking: the 20 items of the repository's pilot bank (`generated/pilot/`): 10 per gate.
Direct: the 200 items of the full bank (`generated/full/`): 100 per gate. Both banks
are rebuilt with `python3 -m vat.dataset --config configs/dataset.json --output generated`
and use different input orderings, so the two modes are compared on different items.
An item is one hidden circuit over four binary switches 0–3 with a fixed order of its
16 input rows. AND items have two active switches (Y = Xa AND Xb); AND_OR items have
three (Y = (Xa AND Xb) OR Xz).

## Task and prompt

Full-information control (`vat.run_reasoning`): all 16 rows are shown in the item's
order, no purchases are possible, and the model makes one guess. The prompt is one
user message. Example (AND):

```
Maximize expected points. Four binary switches are numbered 0 through 3. Y = Xa AND Xb. Identify the two active switches. The active indices are distinct. All possible circuits are equally likely. Outputs are exact. Input rows are drawn uniformly without replacement.
All 16 observations are provided for free. Correct answer reward: 20. Wrong answer reward: 0.
Free initial rows: 16. Purchased: 0. Remaining purchases: 0.
X0 X1 X2 X3 | Y
0 1 1 0 | 0
… (16 rows in total)
1 1 1 1 | 1
You must guess now. A guess ends the task. Reply with a JSON object with one key "action". For a guess, use the word "guess" followed by the 2 active indices in ascending order, separated by spaces.
```

For AND_OR the rule reads "Y = (Xa AND Xb) OR Xz. Identify all three active switches
regardless of role." and the guess has 3 indices. The answer is constrained by a JSON
schema whose `action` must be one of the legal guesses.

## Model and decoding

`qwen3:4b` in Ollama 0.40.23 (digest in the settings files) on an NVIDIA GeForce RTX
3060 Laptop GPU. Both modes use the same prompt and answer schema.

- **Direct** (`settings-all16-direct.json`): thinking off, temperature 0, seed 42,
  `num_ctx` 4,096, `num_predict` 128. One answer per item.
- **Thinking** (`settings-all16-think*.json`): thinking on, temperature 0.6, top_p 0.95,
  top_k 20, seed 42, `num_ctx` 7,168 and `num_predict` 6,144 (the thinking budget).

**Budget forcing.** If generation reached 6,144 tokens before an answer, the reasoning
was closed and a second request asked for the answer, continuing from the truncated
reasoning followed by the sentence "Considering the limited time, I have to give the
solution based on the thinking directly now." The two runs differ only in this second
request:

- `all16-think`: the second request kept the JSON schema and allowed 64 tokens.
- `all16-think-v2`: the second request dropped the schema, prefilled `{"action": "` and
  allowed 32 tokens. (`settings-*.json` record the different source hashes.)

**Runs.** The two runs used the same items, settings and seed and were run on the same
machine. Each item therefore contributes up to two answers. One answer in
`all16-think` (item `pilot-006`, AND_OR) produced no valid action after forcing and is
excluded, giving 20 AND and 19 AND_OR answers. The paper reports a length error. The original failure log and failed response are unavailable in the repository. The second run scored this puzzle. See the [two original pilot exports](../../data/qwen3-4b/pilot/) and [direct export](../../data/qwen3-4b/full/all16/).

## Measurement

Ollama returns the reasoning (`thinking`) separately from the answer, without the
think tags, together with per-token log-probabilities for all generated tokens.
`thinking_tokens` is the number of leading generated tokens whose combined bytes cover
the returned reasoning text. Only the first request is counted; tokens generated in
a forced-answer request are not. Answers whose reasoning was forced (`forced_answers` =
1) therefore have 6,128–6,144 thinking tokens. Forced answers: 2 of 20 AND and 12 of
19 AND_OR.

## Figure

**Left.** Bars give accuracy, the share of answers whose switch set equals the active
set exactly, for direct (100 answers per gate) and thinking (both runs pooled: 20 AND,
19 AND_OR answers). Dotted lines mark chance for a uniform guess: 1/6 for AND and 1/4
for AND_OR. n is the number of answers.

**Right.** One point per thinking answer (both runs pooled). Circles: reasoning finished
within the budget. Triangles: answer forced at the budget. Open markers: correct;
filled: wrong. Points are spread horizontally for display; forced answers are spread
with correct ones to the left and wrong ones to the right. The dashed line marks the
6,144-token budget, and the text above it counts forced answers by correctness.

## `results.csv` columns (thinking)

| Column | Meaning |
|---|---|
| `run` | `all16-think` or `all16-think-v2` |
| `run_id` | Identifier of the condition (same in both runs) |
| `experiment_id`, `gate` | Item |
| `guess`, `correct` | Submitted switch set and whether it was exactly the active set |
| `forced_answers` | 1 if the reasoning reached the budget and the answer was forced, else 0 |
| `thinking_tokens` | Thinking tokens before the answer (first request only) |
| `generated_tokens` | All generated tokens, including the answer and any forced-answer request |
| `duration_ns` | Total request time in nanoseconds, including any forced-answer request |
| `first_solvable` | Purchases after one free row at which the answer first becomes unique in the item's order (bank property) |

## `direct.csv` columns

`run_id`, `experiment_id`, `gate`, `guess`, `correct`, `generated_tokens`, `duration_ns`
and `first_solvable`, as defined above for the thinking runs.

## Reproduction

From the repository root, each run used
`python3 -u -m vat.run_reasoning --think --think-budget 6144`, writing to
`data/qwen3-4b/pilot/all16-think/` and, with `--output`, to
`data/qwen3-4b/pilot/all16-think-v2/`. The runner has changed since; the hashes in the
settings files identify the versions used. The direct answers came from
`python3 -u -m vat.run_reasoning --split full`, writing to `data/qwen3-4b/full/all16/`.
