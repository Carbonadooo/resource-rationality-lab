# Qwen3.5-9B on the matched VAT bank

This branch extends Ethan's `dev_ethan` through `fcd43f6`. It uses Carlos's generator with Ethan's counterbalanced answers and 14-purchase cap. The 9B agent shares the question order, legal moves, scorer, checkpoints and CSV fields with the existing runners. It replaces the model call and the instructions about how to answer. The 4B Ollama and human commands remain available. Resume older batches on their original checkout because the runner checks source hashes.

## Start here

Use Python 3.12, Git and an internet connection for the initial download. All commands run from the repository root. On Windows, substitute `py -3.12` for `python` if needed. No model API, Python packages, Ollama or separate server process is required.

```sh
git clone -b dev_shaoyu_qwen35 https://github.com/Carbonadooo/resource-rationality-lab.git
cd resource-rationality-lab
python -m vat.dataset --config configs/dataset.json --output generated
python -m vat.run_qwen35 --split full --validate-only
python -m vat.setup_qwen35
python -u -m vat.run_qwen35 --split full --experiment-id full-000 --cost 2 --framing gain
```

For an existing clean clone, use `git fetch origin` and `git switch dev_shaoyu_qwen35` instead of cloning. The final command plays one matched AND and AND_OR pair. Use `--limit 1` to try just the first question. The default runs one game at a time. The Windows GPU smoke test used `--parallel 2` on both commands in the [example run](results/qwen35-9b/README.md). Keep that setting the same when resuming.

### Runtime

The installer downloads and verifies the [Q5_K_M GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) (6.58 GB) and [llama.cpp b13407](https://github.com/ggml-org/llama.cpp/releases/tag/b13407). Leave about 10 GB of disk space including archives. The binary goes under `.runtime/` and the model under `models/qwen35/`. Neither goes to Git. The inference server starts on a temporary loopback port and exits at the end of the batch.

- Windows x64 with NVIDIA was tested. Auto setup uses the CUDA 13.5 build when `nvidia-smi` is available. Use `--backend cuda12` on setup for the CUDA 12.4 build if needed. The installer reuses an existing local binary. Move the `.runtime/llama-b13407` folder aside first to change builds.
- For Ubuntu x64 the installer selects CUDA 12.8 or CPU. On Apple silicon it selects the macOS arm64 build. These targets are provided for portability and have not been tested here.
- For CPU-only Windows or Ubuntu, use `python -m vat.setup_qwen35 --backend cpu`. Leave `--parallel 1` and use `--gpu-layers 0` on the runner. If VRAM is limited, automatic offload or a smaller layer count may be slower. Each slot reserves a separate context.
- Already have the GGUF? Run `python -m vat.setup_qwen35 --model /path/to/Qwen3.5-9B-Q5_K_M.gguf` once to verify it and remember its location in the ignored `.runtime/` directory. You can also use `--model-only` with an installed `llama-server` on PATH, or pass `--server /path/to/llama-server` to the runner. The model digest is checked before inference. A custom runtime's version and binary hash are recorded.

## Select, export and replay questions

Generation and export work without the model. A [two-question JSONL example](examples/qwen35/full-000.jsonl) is included. Each line has the prompt, legal actions and identifiers. Sequential prompts contain only the free opening evidence. To export, use a new destination path each time.

```sh
python -m vat.run_qwen35 --split full --experiment-id full-000 --cost 2 --framing gain --export-prompts logs/openings.jsonl
python -m vat.run_qwen35 --split full --gate and_or --cost 10 --framing loss --encoding sentences --limit 5 --export-prompts logs/sentences.jsonl
python -m vat.run_qwen35 --split full --condition resolved9 --export-prompts logs/identification.jsonl
python -u -m vat.run_qwen35 --split full --run-id ebada9ee294807bf2e1a4feea28c21573bce16892a6ae6cf4a8c128d9c62ca5f
```

Reuse the same split, view and encoding as the exported ID. Omit `--export-prompts` to play that selection. `--limit N` always takes the first N matching questions in bank order. A rerun skips completed games within that subset. Raise or remove the limit to expand it. `--bank PATH` selects another generated parent directory containing `pilot/` and `full/`.

| View | Full bank | What the model sees |
| --- | ---: | --- |
| `--condition sequential` (default) | 1,000 games | One free row. Each buy reveals the next row. At most 14 buys. |
| `--condition all16` | 200 questions | All rows free. One guess per gate and ordering using Ethan's neutral controls. |
| `--condition resolved9` | 10 questions | Nine free rows. First uniquely identifiable prefix per answer set and gate. |

The last view is a diagnostic sample selected using the private truth table. It tests identification under sufficient evidence. A smaller bank may not have all ten sets. It cannot estimate accuracy across the original games. All three views use the same model configuration.

```sh
python -u -m vat.run_qwen35 --split full --condition all16 --experiment-id full-000
python -u -m vat.run_qwen35 --split full --condition resolved9
python -u -m vat.run_qwen35 --split pilot --gate and --cost 2 --framing loss --limit 3
```

Use `--split full` without filters to run all 1,000 purchase conditions. This can take days. The small checks above are usually a better first step.

## Decoding and scoring

The [pinned configuration](configs/qwen35.json) disables thinking at the server and chat template. The model generates a free-form explanation, then a final one-line JSON action. Sampling uses temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 1.5, repeat penalty 1.0 and seed 42. Each decision has a 16,384-token generation cap plus 2,048 context tokens for the prompt and template. No choice logits, grammar masking or forced answers are used. Hardware, runtime and batching can affect sampled text.

Only a complete, legal final action advances the game. For example, the last line can be `{"action":"buy"}` or `{"action":"guess 0 2 3"}`. Sentence mode uses switch names such as `{"action":"guess one three four"}`. The parser also accepts one complete JSON object spanning multiple lines, optionally inside a Markdown code block. A truncated reply, an invalid action, a service failure or a buy at the cap stays unscored. A fresh prompt after a buy shows the newly revealed row, cost and counters. No previous reasoning is fed back.

The scorer uses Ethan's reward of 20 for the correct set and 0 otherwise. AND_OR requires all three switches, including the OR input, regardless of role. Net reward subtracts expenditure. Score adds the original purchase allocation back to net reward. Full-information and nine-row controls have no purchase cost. The `first_solvable` and `initial_evidence` fields describe the source puzzle, even in the controls.

## Inspect or resume

The default output is `data/qwen35-9b/<split>/<view>/`, with `direct`, `all16` and `resolved9-direct` as the digits views. Sentence versions add `-sentences`. Use `--output` for a separate replication, especially with a different `--budget`, `--seed` or device. Running the identical command skips completed cases and retries unfinished ones from the last paid observation.

- `settings.json` records the model, runtime, sampler, hardware and data and source hashes.
- `results.csv` contains one row per completed game. Group on the experiment ID and gate to compare matched framings. Report failed attempts separately.
- `runs/<run_id>.json` records the executed actions and terminal score. Each decision's `attempt` indexes `reasoning/<run_id>.json` under `attempts`.
- The latter keeps the actual prompt, legal choices, raw response, free-form `explanation`, parsed action, timing and token counts. The dedicated `thinking` field is empty by design. Explanations are model outputs and do not establish internal mechanisms. No activations are collected.
- `failures.jsonl` records unsuccessful attempts. Reusing the same folder preserves their history even after successful retries. `server.log` contains runtime diagnostics.

Run the offline tests with `python -m unittest discover -s tests -v`. They cover visibility, response parsing, capped and malformed answers, buying, resuming after a failure and matched scoring.
