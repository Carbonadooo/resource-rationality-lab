# Qwen3.5-9B smoke test

[Install and run](../../RUN_QWEN35.md) · [Opening prompts](../../examples/qwen35/full-000.jsonl) · [Scored rows](results.csv)

This check uses one ordering, `full-000`, with two different gates from Ethan's counterbalanced bank. The four rows below exercise generation, parsing and scoring. They are too few and too closely related to estimate accuracy.

| Evidence | Gate | Possible sets at decision | Final action | Generated tokens |
| --- | --- | ---: | --- | ---: |
| One free row, gain, cost 2 | AND | 5 | guess 0 1 | 6,810 |
| One free row, gain, cost 2 | AND_OR | 4 | guess 0 2 3 | 8,214 |
| All 16 rows, no purchase | AND | 1 | guess 0 1 | 1,904 |
| All 16 rows, no purchase | AND_OR | 1 | guess 0 2 3 | 5,269 |

All four choices match the key. The two opening guesses happened to be correct despite ambiguity. The AND explanation explicitly chose the first remaining pair. The all16 AND_OR response returned a valid three-line JSON object in a Markdown block. The original single-line parser rejected that response. After fixing the parser we replayed the four saved responses against their original prompts and legal actions without sampling again. The CSV includes the recovered choice.

The runs used [the checked-in defaults](../../configs/qwen35.json) with two parallel slots, digits, seed 42 and llama.cpp b13407 on a Windows RTX 5070 Ti Laptop GPU. No grammar was applied to the text. The runner extracted only the last JSON action. Each decision had 16,384 output tokens and a context of 18,432 tokens. Generated text and token counts may vary across runs.

```sh
python -u -m vat.run_qwen35 --split full --experiment-id full-000 --cost 2 --framing gain --parallel 2
python -u -m vat.run_qwen35 --split full --experiment-id full-000 --condition all16 --parallel 2
```

To inspect purchases, change `--framing gain` to `--framing loss` in the first command. In the additional loss check, the AND model bought twice at the start. Its second prompt included the paid row and 13 remaining purchases. The two framings offer identical payoffs for every purchase count. This one paired example cannot establish a framing effect.

Raw attempts and model files stay local. The checked-in summary is outside the active output folders so that a fresh checkout runs the model instead of treating these examples as completed work.
