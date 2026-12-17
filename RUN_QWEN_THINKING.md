# Running the Qwen3-4B thinking experiments

This guide runs the thinking-mode batches on a machine with an NVIDIA GPU with
at least 12 GB of memory (tested target: RTX 4070 Ti). It needs only Python 3.10+
(standard library), Git and [Ollama](https://ollama.com/download). No PyTorch or
other packages are required. Commands are given for Windows PowerShell; on
Linux or WSL use `python3` instead of `py`.

## Why this machine

Thinking replies often need more than 4,000 reasoning tokens. A 6 GB laptop GPU
cannot hold a long enough context, so part of the model spills to the CPU and
requests slow down or time out. With 12 GB the whole model and a 17k-token
context fit on the GPU.

## 1. Set up

```powershell
git clone https://github.com/Carbonadooo/resource-rationality-lab.git
cd resource-rationality-lab
git checkout dev_ethan
ollama pull qwen3:4b
ollama list
```

`ollama list` must show `qwen3:4b` with ID `359d7dd4bcda`. If it shows a
different ID, stop and report it: results from a different model build are
not comparable. Please also note your Ollama version (`ollama --version`).
The original runs used 0.40.23.

## 2. Rebuild the puzzle bank and check it

The bank is generated deterministically and is not stored in Git.

```powershell
py -m vat.dataset --config configs/dataset.json --output generated
Get-FileHash generated\full\*.json -Algorithm SHA256
```

On Linux use `sha256sum generated/full/*.json`. These three hashes must match
(other files in the folder are not checked):

| File | SHA-256 |
|---|---|
| `answer_key.json` | `76d1c5562f1e81e7b9b94c94c381510dcab6d80345a9d6b29fd3f2d25176282e` |
| `manifest.json` | `ba16e16d922aa9b36b0932d316b5722d629548ba2c0f15160da1394d6b3a459b` |
| `runs.json` | `06d8a83d774437544873ce10cb503f2c081581f784a8a0ddba92d3ae85da6411` |

PowerShell prints them in upper case, which is fine. Stop if any differ.

## 3. Smoke test (about 5 minutes)

Keep the Ollama app running. Then run three puzzles into a throwaway folder:

```powershell
py -u -m vat.run_reasoning --split full --think --think-budget 16384 --limit 3 --output smoke-test
ollama ps
```

While it runs, `ollama ps` in a second window must show `100% GPU`. If it shows
a CPU share, close other GPU programs or lower the budget to `12288`. Each line
of output reports `correct=` and `thinking_tokens=`. Delete `smoke-test`
afterwards.

## 4. Main runs: full-information control (overnight)

Each puzzle shows all 16 observations for free and asks for one guess. This
measures whether reasoning lets the model infer the switches at all. Run the
two evidence formats one after the other:

```powershell
py -u -m vat.run_reasoning --split full --think --think-budget 16384
py -u -m vat.run_reasoning --split full --think --think-budget 16384 --encoding sentences
```

- Each command covers 200 puzzles. Expect roughly 1–2 minutes per puzzle, so
  several hours per command. Progress prints after every puzzle.
- Prevent sleep while it runs (Windows: Settings → System → Power → Sleep:
  Never, or `powercfg /change standby-timeout-ac 0`).
- To stop, press Ctrl+C. To resume, rerun the identical command. Finished
  puzzles are skipped. Do not change `--think-budget` between resumes: the runner
  refuses to mix settings in one folder.
- The final lines report accuracy by gate. Chance is 16.7% for `and` and 25%
  for `and_or`.

Results are written to `data/qwen3-4b/full/all16-think/` and
`data/qwen3-4b/full/all16-think-sentences/`.

### What the runner does when reasoning runs long

If the reasoning reaches the 16,384-token budget, the runner closes it and asks
the model to answer from the reasoning so far (budget forcing). The decision is
still scored but marked `forced` in `runs/` and counted in the
`forced_answers` column. Nothing needs to be done about these.

`failures.jsonl` appears only if a reply could not be used even after forcing.
Those puzzles stay pending. Rerun the same command once to retry them.

## 5. Send the results back

Zip and send both folders, keeping their paths:

```powershell
Compress-Archive -Path data\qwen3-4b\full\all16-think, data\qwen3-4b\full\all16-think-sentences -DestinationPath qwen-thinking-results.zip
```

Each folder contains `settings.json` (model, Ollama version, GPU, options and
input hashes), `results.csv`, per-puzzle `runs/`, full reasoning traces in
`reasoning/` (about 1–2 MB per puzzle), and `failures.jsonl` if any. The
recipient unzips into the repository root, so the folders land in
`data/qwen3-4b/full/`. The notebook `notebooks/baseline-heuristics.ipynb`
then picks them up automatically.

## Optional later phase: thinking purchase experiment

Only run this if asked, after the control shows accuracy clearly above chance.
It plays all 1,000 purchase conditions, and every purchase is another thinking
request, so it takes days rather than hours:

```powershell
py -u -m vat.run_local --split full --think --think-budget 16384
```

Results go to `data/qwen3-4b/full/think/`. Add `--encoding sentences` for the
sentence version (`think-sentences/`). Use `--limit 20` to run in chunks; each
rerun continues where the last stopped.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Install the model with ollama pull qwen3:4b` | Run `ollama pull qwen3:4b` and make sure the Ollama app is running. |
| `Generate the bank ...` | Run step 2 from the repository root. |
| `Settings or bank changed` | The folder was started with different settings, code or GPU. Use the original settings or move the folder aside. |
| `Ollama error ... Retrying` | Temporary. If it repeats, restart the Ollama app; the runner resumes safely. |
| `BlockingIOError` or a permission error on `.lock` | Another runner is already writing to that folder. Run one command at a time. |
| `ollama ps` shows CPU usage | Lower `--think-budget` (for example 12288) in a fresh folder. |
