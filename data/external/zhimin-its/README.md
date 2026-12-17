# Zhimin Hu et al. — Inference-Time-Scale-Adaptation (imported)

Source: <https://github.com/Paleuna/Inference-Time-Scale-Adaptation>, commit
`b4f69f4514fe3bca432336053edf8c0055d3da46` (MIT license, copied as `LICENSE`).
Paper: Hu, Roshan & Varma (2026), *Are More Tokens Rational? Inference-Time Scaling
in Language Models as Adaptive Resource Rationality*, CogSci 2026,
[arXiv:2602.10329](https://arxiv.org/abs/2602.10329).

`convert.py` regenerates both CSV files from a checkout of the source repository.
It keeps evidence, predictions, scores and strategy labels and drops raw model
responses and judge explanations, which remain in the source repository. It
checks that every trajectory shows the same evidence as its dataset item.

## Task

Each item shows a fixed list of trials over `num_vars` binary variables (3–16)
and names one of ten two-input functions of hidden variables A and B. The model
must identify the two variables. Trial lists are designed to identify the answer
uniquely, starting from a minimum number of trials plus `trials_delta` (0–5)
extra trials. There are 5 samples for each function, variable count and delta.

## `items.csv` (3,000 rows)

| Field | Meaning |
|---|---|
| `function`, `num_vars`, `trials_delta`, `sample` | Unique item key |
| `num_trials`, `difficulty_ratio` | Trial count and the source's difficulty measure |
| `ground_truth` | JSON list `[A, B]` of variable indices. Order gives roles for asymmetric functions. |
| `inputs`, `outcomes` | JSON lists of trial rows and their outputs, in presentation order |

## `trajectories.csv` (18,000 rows)

| Field | Meaning |
|---|---|
| `condition` | `deepseek-r1`, `deepseek-v3`, `deepseek-v3-force`, `qwen3-instruct`, `qwen3-instruct-force`, `qwen3-thinking` |
| `model_name` | Together API model ID. The Qwen conditions use Qwen3-Next-80B-A3B. |
| item key | Join to `items.csv` on `function`, `num_vars`, `trials_delta`, `sample` |
| `prediction` | JSON list of predicted indices. Free-response sets are sorted; `-force` answers keep their stated order. |
| `is_correct` | Source correctness after the authors' manual review |
| `char_count` | Length of the model response in characters |
| `strategy_type` | LLM-judge label: `elimination`, `permutation` or `none`. Empty for unanalyzed conditions. |

`-force` conditions require a direct answer without reasoning, comparable to
this repository's direct (non-thinking) Qwen3-4B runs.
