# Sequential Variable Attribution Task

Code and data for *Characterizing Rationality in a Language Model Using a Markov Decision Formulation of the Variable Attribution Task*.

Given one free observation, the model can buy another row or guess the relevant switches. Correct guesses earn 20 points. Both framings add the price times the unused purchase allowance. The planner averages over unseen inputs and stops on ties. The model sees only revealed evidence.

| Paper result | Inputs and analysis |
|---|---|
| Tables 2–3 and Figures 2–3 | [Qwen3-4B purchasing](data/qwen3-4b/full/direct) (1,000 games), [sentence control](data/qwen3-4b/full/direct-sentences) and [stopping baselines](final_experiments/baseline_stopping) |
| Figure 4 | [First decision](final_experiments/gain_loss_framing) across 12,000 prompts. From the [12,800 original rows](data/qwen3-4b/full/framing-probe), exclude the 800 marked `loss_balance`. |
| Figure 5 | [Full information](final_experiments/thinking_tokens) with 45/200 correct in direct mode and 36/39 scored attempts across two thinking runs on the same 20 puzzles. The first run had no valid answer for AND-OR `pilot-006`. |
| Tables 3–4 and Figure 2 | [Qwen3.5-9B](results/qwen35-9b) on 100 matched games per setting. Direct scored 23/100. Thinking scored 27/100 at T = 1, 34/100 for A and 48/100 for B. [Stopping analysis](final_experiments/thinking_stopping/tables.md) covers 579 decisions. |
| Figure 6 | [Letter choices and activations](results/qwen3-4b) from 1,000 games and 2,484 decisions. [Strict probes](analysis/out) use folds grouped by ordering. |

Twenty games informed the choice of A and B. On the other 80 games A scored 26/80 and B scored 37/80. The three thinking ZIPs contain settings, game outcomes and per-turn logs. Join by `run_id` and sort by `step`. Generated explanations do not establish what caused a decision.

## Reproduce the paper from saved data

Use Python 3.12 from the repository root. These commands require no model or GPU.

```sh
python -m pip install numpy==2.3.3 pandas==2.3.3 scipy==1.16.2 matplotlib==3.10.6 seaborn==0.13.2 scikit-learn==1.9.0
python -m unittest discover -s tests -v
python -m figures.data
python -m figures.table_benchmarks
python final_experiments/thinking_stopping/make_data.py
python final_experiments/thinking_stopping/summarize.py
python -m figures.fig_purchases
python final_experiments/baseline_stopping/make_data.py
python final_experiments/baseline_stopping/plot.py
python final_experiments/gain_loss_framing/plot.py
python final_experiments/thinking_tokens/plot.py
python -m figures.fig_internal
```

`figures.data` prints the planner means and paired loss-minus-gain intervals. The original [Figure 2](figures/fig_purchases.pdf) and [Figure 6](figures/fig_internal.pdf) are preserved next to the plotting code. Figure 1 illustrates the task and has no experimental data. The other commands write to `figures/latex`, `figures/out` and the corresponding experiment directories. Purchase log-odds correlations use all decisions.

**Optional probe refit.** The saved Figure 6 scores are sufficient for plotting. To recompute them from the ten activation ZIPs, use the versions above and run `python -m analysis.run_probes` before `python -m figures.fig_internal`. In scikit-learn 1.9.0, `GroupKFold` uses a stable sort when orderings have equal numbers of decisions. Older versions can produce different folds and scores on the same data. The five test folds contain 496, 498, 497, 496 and 497 decisions.

## Regenerate the two banks

The main bank uses 100 input orders per gate, counterbalanced answers and 14 optional purchases. The earlier letter protocol uses random answers, eight optional purchases and its original run IDs. Each bank crosses two gates with five price and wording conditions at seed 42.

```sh
python -m vat.dataset --config configs/dataset.json --output generated
python -m vat.run_qwen35 --full100 --validate-only
python -m vat.framing_probe --dry-run --wordings final_experiments/gain_loss_framing/wordings.json
python -m vat.dataset --config configs/letters.json --output generated-letters
python run_sequencing.py --manifest generated-letters/full/manifest.json --runs generated-letters/full/runs.json --output logs/letters --validate-only
```

## Optional model runs

- For Ollama with `qwen3:4b` (Q4_K_M, digest prefix `359d7dd4bcda`), use `python -m vat.run_local --output logs/direct`, adding `--encoding sentences` with a fresh output path for the control. Use `python -m vat.framing_probe --output logs/framing` for the original six wordings or add the `--wordings` argument above for the five plotted wordings.
- For the full-information controls, see [the run descriptions](final_experiments/thinking_tokens). The sequential `full/direct` and second `all16-think-v2` runs used uncommitted changes. The archived scores support reanalysis, but exact reruns of these two versions are unavailable.
- For the letter protocol, install PyTorch and Transformers and remove `--validate-only` from the last command. The reported run used CUDA and BF16.
- For 9B, use a Git checkout to preserve the line endings checked by the archived scripts. Run `python -m vat.setup_qwen35`, then `python -m vat.run_qwen35 --full100` for direct mode. For each thinking run, place that ZIP's `settings.json` and the Python files inside `reproduce/` directly into a fresh `logs/` directory. Run `python -u logs/replay.py` for A or B and `python -u logs/think100.py` for T = 1. Sampling may vary across hardware.

For the original runner files, extract the relevant ZIP into a **separate disposable checkout** after generating its bank. It replaces files under `vat/`. The [first 4B thinking snapshot](data/qwen3-4b/pilot/all16-think/reproduce.zip) uses `python -m vat.run_reasoning --think --think-budget 6144 --output logs/first`. The [9B direct snapshot](results/qwen35-9b/full100/reproduce.zip) uses `python logs/run_long100.py --output logs/direct9b` after model setup. Source hashes match the recorded settings.

The experiment sources come from Carlos's task generator, Ethan's 4B experiments and stopping analysis, Boyuan's letter runs, Shaoyu's matched 9B runs and Sean's figures and probes. Source snapshots include `ee756a3`, `010b4bd`, `46509a2`, `d4aa132` and `a5e4dc9`, respectively.
