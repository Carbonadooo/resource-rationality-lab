# Qwen3.5-9B smoke test

[Install and run](../../RUN_QWEN35.md) · [Opening prompts](../../examples/qwen35/full-000.jsonl) · [Scored rows](results.csv)

This check uses one ordering, `full-000`, with two different gates from Ethan's counterbalanced bank. The six games test generation, parsing and scoring. They share an input order and cannot establish accuracy or a framing effect.

| Evidence | Gate | Buys | Possible sets at final guess | Final action | Tokens per game |
| --- | --- | ---: | ---: | --- | ---: |
| One free row, gain, cost 2 | AND | 0 | 5 | guess 0 1 | 6,810 |
| One free row, gain, cost 2 | AND_OR | 0 | 4 | guess 0 2 3 | 8,214 |
| One free row, loss, cost 2 | AND | 9 | 1 | guess 0 1 | 84,894 |
| One free row, loss, cost 2 | AND_OR | 0 | 4 | guess 0 2 3 | 11,893 |
| All 16 rows, no purchase | AND | 0 | 1 | guess 0 1 | 1,904 |
| All 16 rows, no purchase | AND_OR | 0 | 1 | guess 0 2 3 | 5,269 |

All six final guesses matched the key. Three guesses came after just the free row, when four or five sets were still possible. The gain AND explanation explicitly chose the first remaining pair.

In the loss AND game the model bought nine rows and guessed at row 10, the first point at which only one pair fit the evidence. The number of possible pairs after each row was 5, 5, 3, 3, 3, 2, 2, 2, 2, 1. The model spent 18 for a reward of 20, giving a net reward of 2 and a score of 30 including the starting allocation of 28. Gain and loss have the same payoffs for every purchase count.

Across 15 decisions, the longest reply used 11,893 tokens. No reply reached the cap. The loss AND token total spans ten decisions.

The runs used [the checked-in defaults](../../configs/qwen35.json) with two parallel slots, digits, seed 42 and llama.cpp b13407 on a Windows RTX 5070 Ti Laptop GPU. No grammar was applied to the text. The runner extracted only the last JSON action. Each decision had 16,384 output tokens and a context of 18,432 tokens. Generated text and token counts may vary across runs.

```sh
python -u -m vat.run_qwen35 --split full --experiment-id full-000 --cost 2 --framing gain --parallel 2
python -u -m vat.run_qwen35 --split full --experiment-id full-000 --cost 2 --framing loss --parallel 2
python -u -m vat.run_qwen35 --split full --experiment-id full-000 --condition all16 --parallel 2
```

The all16 AND_OR response ended in a valid three-line JSON object in a Markdown block. The initial single-line parser rejected it. After fixing the parser, we replayed all 15 saved responses through the shared agent interface with the original prompts and legal actions. The CSV includes the recovered choice. No reply was resampled for this check.

Raw attempts and model files stay local. The checked-in summary is outside the active output folders so that a fresh checkout runs the model instead of treating these examples as completed work.
