# Results index

One place to see every experiment the team has run, where its data lives, and how it pairs with the rest.
Last updated December 17, 2026. Chance is 1/6 for AND and 1/4 for AND_OR.

## Matched bank (`generated/`, rebuild with `python3 -m vat.dataset --config configs/dataset.json --output generated`)

Runs on this bank share `run_id`, `experiment_id`, `gate`, `cost` and `framing`, so they pair condition by condition.
The full split has 100 orderings × 2 gates × 5 conditions (1,000 runs); the pilot has 10 orderings (100 runs).
One row is free, up to 14 more can be bought.

| Experiment | Who | Model and setup | Size | Status | Headline | Data |
|---|---|---|---|---|---|---|
| Purchase task, direct | Ethan | Qwen3-4B (Ollama Q4), no thinking, JSON choice, temperature 0 | 1,000 full + 100 pilot | Done | 22.1% correct (AND 19.6%, AND_OR 24.6%). Nearly fixed answers. Buys more at higher prices (2.5 / 4.5 / 4.6 rows at cost 0 / 2 / 10). | `data/qwen3-4b/{full,pilot}/direct/` |
| Purchase task, direct, sentences | Ethan | Same, evidence written as English sentences | 1,000 full | Done | 21.0%. Never buys. Fixed answers change to `one two` / `one two three`. | `data/qwen3-4b/full/direct-sentences/` |
| Full-information control, direct | Ethan | All 16 rows free, one guess, no thinking | 200 full × 2 encodings | Done | Digits 21% / 24%, sentences 22% / 25%. At chance with complete evidence. | `data/qwen3-4b/full/all16{,-sentences}/` |
| Full-information control, thinking | Ethan | Thinking, 6,144-token budget with budget forcing, 6 GB GPU | 20 pilot × 2 runs | Done | AND 20/20, AND_OR 16/19. Natural answers 25/25; all misses are forced AND_OR answers. One unscored attempt. | `data/qwen3-4b/pilot/all16-think{,-v2}/` |
| Full-information control, thinking, 16k | Ethan's teammate | Thinking, 16,384-token budget, RTX 4070 Ti, see `RUN_QWEN_THINKING.md` | 200 full × 2 encodings | Running elsewhere | — | will be `data/qwen3-4b/full/all16-think{,-sentences}/` |
| Purchase task, thinking | Ethan | Thinking, 6,144-token budget, pilot split | 20 of 100 planned | Not started cleanly | Early attempts (archived) forced every decision at the budget. Bought 2 rows at cost 0, none at cost 2 or 10 on one puzzle. | `data/qwen3-4b-archive/pilot-think-*` |
| Purchase task, Qwen3.5-9B | Shaoyu | Qwen3.5-9B Q5_K_M (llama.cpp), no thinking, written explanation then JSON action, temperature 1 | 100 sampled full conditions (10 per gate × condition) | Done | 23% (AND 20%, AND_OR 26%). First-listed answers common (`0 1` 56%, `0 1 2` 44%). Buys less when rows cost points (1.35 at cost 0, 0.25–0.45 otherwise). 84% of guesses consistent with the evidence. | `results/qwen35-9b/full100/` (decision traces in `turns.csv.gz`) |
| Purchase task, Qwen3.5-9B smoke test | Shaoyu | Same model, 16k budget, free-form output | 6 conditions on `full-000` | Done | 6/6 correct. | `results/qwen35-9b/results.csv` |
| Human play | Anyone | `python3 -m vat.play_human --participant P01`, same prompts, one condition per puzzle | — | Tool ready, no data yet | — | `data/humans/` (git-ignored) |

## Other banks (do not pair by puzzle)

| Experiment | Who | Model and setup | Size | Headline | Data |
|---|---|---|---|---|---|
| Letter-choice purchase task | Boyuan | Qwen3-4B (Transformers, BF16), greedy choice among letters A–G, earlier bank with an 8-purchase cap | 1,000 full + 100 pilot | 18% (AND 13%, AND_OR 23%). Always `V2 V3` / `V0 V2 V3`. Strong framing effect at cost 10 on AND_OR (4.81 rows with loss wording, 0.94 with gain). | `results/qwen3-4b/*.jsonl` |
| Decision activations | Boyuan | 37 layers × 2,560 hidden-state values at the action token, per decision | 2,731 decisions | Not yet analyzed | 11 ZIPs (~400 MB) on branch `dev_boyuan_qwen` only |
| Inference-time scaling (CogSci 2026) | Zhimin Hu et al. | Qwen3-Next-80B and DeepSeek R1/V3, thinking, instruct and forced-direct; 10 two-input functions, 3–16 variables, fixed evidence lists | 3,000 items × 6 conditions | Forced direct 10–15% (near chance); reasoning 85–100%. Reasoning length tracks information demand. Elimination replaces pair-testing as variables increase. | `data/external/zhimin-its/` |

## Analyses

| Notebook | Contents |
|---|---|
| `notebooks/baseline-heuristics.ipynb` | Bayesian stopping policies on the matched bank; Qwen3-4B replayed through the same scorer (regret, consistency, framing, purchases against the optimal planner); full-information control; thinking pilot; Qwen3.5-9B against references on its 100 conditions. |
| `notebooks/boyuan-framing.ipynb` | Boyuan's letter runs: first-decision probability of buying under gain, loss and neutral wording, paired by puzzle; pilot replication; sensitivity to the free row; realized purchases; DP-policy reference with an 8-purchase cap. |
| `notebooks/framing-probe.ipynb` | First-decision probability of buying on the current bank under matched neutral, gain and loss wordings, with and without a stated total, plus Boyuan's starting-balance sentence (`vat.framing_probe`). |
| `notebooks/zhimin-comparison.ipynb` | Zhimin's items replayed with our Bayesian measures; evidence structure; our stopping policies on his lists; direct-answer evidence use; effort against information demand; strategy by size. |

## Cross-cutting findings so far

1. **Without reasoning, every model tested ignores most of the evidence.** Qwen3-4B (two runtimes, three answer formats), Qwen3.5-9B and Zhimin's 80B forced-direct conditions all score near chance and favor a fixed or first-listed answer.
2. **With reasoning, the inference is solved.** Qwen3-4B thinking gets every answer right when its reasoning finishes within budget. Zhimin's reasoning models score 85–100%.
3. **Stopping is where the open questions are.** Direct-mode buying is either price-insensitive (Qwen3-4B), framing-driven (Boyuan's letters) or mildly price-sensitive (Qwen3.5-9B). The thinking purchase task is the first test of reasoned stopping and still needs a budget large enough for purchase decisions to finish naturally.

## Archive

`data/qwen3-4b-archive/` holds failed or superseded attempts: temperature-0 thinking truncations, and pilot thinking purchase runs stopped to fix forced-answer parsing. They are git-ignored and not used in any analysis.
