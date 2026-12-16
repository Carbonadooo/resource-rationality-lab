# Local Qwen3-4B experiments

Run commands from the repository root on branch `dev_boyuan_qwen`. The sequencing runner reads files directly. Each run writes to your own machine and requires no shared server.

## Setup

The tested environment used Python 3.11, PyTorch 2.9.1 with CUDA 12.8, Transformers 4.57.6 and an RTX 5070 Ti Laptop GPU. On Windows with a compatible NVIDIA driver, use PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install transformers==4.57.6
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

On other systems use the [PyTorch installer](https://pytorch.org/get-started/locally/) for your platform and install the same Transformers version. The loader uses BF16 on CUDA and float32 on CPU. The first model run downloads approximately 8 GB from Hugging Face at revision `1cfa9a7208912126459214e8b04321603b3df60c`. A predownloaded checkpoint in `models/Qwen3-4B/` takes precedence.

## Run the four-variable example

The included fixtures use a single synthetic ordering and two deterministic truth tables for integration testing. The team dataset and its field guide were unavailable when this adapter was developed. Check the field names and payoff conventions against the source files before running the study.

```powershell
.\.venv\Scripts\python.exe run_sequencing.py --manifest examples/sequencing/manifest.json --output logs/demo-off
.\.venv\Scripts\python.exe run_sequencing.py --manifest examples/sequencing/manifest.json --output logs/demo-on --thinking --budget 256 --limit 1
```

For a new batch, pass its manifest path and a fresh output directory. The runner reads the adjoining `runs.json` or an explicit `--runs` path. Start with `--validate-only`, then `--limit 1`. Omitting the limit runs all records. Repeating a command skips completed games whose inputs and settings match and whose activation files are present. Use a separate output directory for a different protocol or model.

## Input contract

- `manifest.json` has an `experiments` array with a unique `experiment_id`, `gate` (AND or AND_OR), and 16 ordered `observations`. Each row has `inputs` (four bits) and `output` (one bit). An object keyed by experiment ID also works. The default purchase limit is 8.
- `runs.json` is an array or an object containing a `runs` array. Each run has `run_id`, `experiment_id`, `cost`, `framing`, `payoff_text`, and `initial_observations` (count or matching prefix). The optional `max_purchases` overrides the manifest. IDs for output files use letters, digits, underscores and hyphens.
- Supply the exact participant-facing payoff text, including price. The program uses that wording verbatim. Check that it describes the same numerical payoffs as the scoring fields.
- The runner only reads the two inputs above. Keep answer keys, analyses, optimal policies and unrevealed rows out of payoff text. The prompt builder receives only the visible prefix and the task fields needed for display.

## Protocol and output

Each decision uses a fresh prompt with the gate, uniform prior, payoff text, visible rows, remaining purchases and available actions. The included games give one free row. A purchase reveals one more. A guess terminates the game. The player must guess after the purchase limit. An AND guess selects an unordered pair. An AND_OR guess selects the three relevant inputs irrespective of which input is OR. After completion, the scorer checks which input flips change the output on the full table. The score equals 20 for a correct set or 0 for a wrong set, minus cost times purchases. The gain example starts at minus eight fees to preserve this equivalence.

Every game has one JSON record and one NumPy array per decision. Join records to inputs by run ID. Each decision stores the prompt, available options, chosen letter, parsed action, raw generated text, thinking text and token count, timing, logits, probabilities and activation filename.

- The model chooses greedily among single-token letters after the fixed prefix `Answer:`. A buys a row when available. The remaining letters identify guesses in lexicographic order. Probabilities are the softmax of legal letter logits conditional on the prompt and any thinking. They measure relative preference among those letters. The fixed mapping can introduce letter preferences.
- Thinking uses a 4,096-token default budget. At the budget limit the runner closes the thinking section before scoring the letters and sets `forced_thinking_end`. Report capped decisions separately. Raw output concatenates generated text and the chosen letter, omitting runner-inserted delimiters and prefixes.
- Activations have shape (37, 2560) for Qwen3-4B. They are float16 hidden states at the final prefix token that predicts the action. Row 0 is the embedding, followed by model hidden states in Transformers order. Load with `numpy.load(path, allow_pickle=False)`.
- Game time excludes model loading and includes the first GPU warm-up when applicable. On the test laptop, the first AND example took 15.53 seconds with thinking off and 26.42 seconds with thinking capped at 256 tokens. Startup added 12.53 and 10.66 seconds respectively. Both games ended after one decision. The other nine thinking-off games took 0.078 to 0.375 seconds each. Rebenchmark on the real sequences before estimating the full run.

## Original web game

For the original VAT protocol, start `python -m vat` in the environment and run `python play_qwen.py --seed pilot-001 --cost 2 --thinking` in a second terminal using the same interpreter. Omit `--thinking` for greedy direct replies. This mode uses the web server's JSON actions, including the guarantee. Its results live in `logs/` and `model_logs/`. Keep them separate from the four-variable letter task.
