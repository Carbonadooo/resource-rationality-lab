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

## Reproduce the matched experiment

Generate the two sets with the checked-in configuration from the [dataset field guide](generated-data.md). The pilot has 100 games and the full set has 1,000 games. Both use the same five conditions for each gate and ordering. The pilot and full sets have distinct seeds.

```powershell
.\.venv\Scripts\python.exe -m vat.dataset --config configs/dataset.json --output generated --summary
.\.venv\Scripts\python.exe run_sequencing.py --manifest generated/pilot/manifest.json --output logs/matched/pilot
.\.venv\Scripts\python.exe run_sequencing.py --manifest generated/full/manifest.json --output logs/matched/full
.\.venv\Scripts\python.exe run_sequencing.py --manifest generated/pilot/manifest.json --output logs/matched/pilot-thinking --thinking --budget 256 --limit 1
```

The last command repeats the first pilot game with a 256-token thinking budget per decision. Keep this timing check separate from the two thinking-off sets.

The runner reads `runs.json` next to the manifest unless given `--runs`. A trial is identified by both `experiment_id` and `gate`. The trusted runner uses the adjoining `answer_key.json` to validate the table, reveal the appropriate output after a purchase and check the final answer. Only the prompt and legal action mapping go to the model. The prompt includes the exact payoff text, gate, prior, counters and currently visible rows. The analysis and oracle files are unnecessary for inference.

Use `--validate-only` to check all inputs before loading weights. Set `--limit 1` to play just the first game. Repeating a command skips completed games with matching inputs, settings and activation files. Use separate output directories for each condition set and thinking mode.

The original self-contained [examples](../examples/sequencing/) still work with `--manifest examples/sequencing/manifest.json`. These fixtures define complete observation tables under `experiments` and use a zero starting balance. Keep example results separate from matched data.

## Protocol and output

Each decision uses a fresh prompt with the gate, uniform prior, payoff text, visible rows, remaining purchases and available actions. The included games give one free row. A purchase reveals one more. A guess terminates the game. The player must guess after the purchase limit. An AND guess selects an unordered pair. An AND_OR guess selects the three relevant inputs irrespective of which input is OR. After completion, the scorer checks which input flips change the output on the full table. For the matched dataset, both framings give 20 points for a correct set or 0 for a wrong set, plus the value of unused purchases. With price c the final score is `20 * correct + c * (8 - purchases)`. The starting balance is constant within a price. Subtract it for comparisons across prices.

Every game has one JSON record and one NumPy array per decision. Join records to inputs by run ID. Each decision stores the prompt, available options, chosen letter, parsed action, raw generated text, thinking text and token count, timing, logits, probabilities and activation filename.

- The model chooses greedily among single-token letters after the fixed prefix `Answer:`. A buys a row when available. The remaining letters identify guesses in lexicographic order. Probabilities are the softmax of legal letter logits conditional on the prompt and any thinking. They measure relative preference among those letters. The fixed mapping can introduce letter preferences.
- Thinking uses a 4,096-token default budget. At the budget limit the runner closes the thinking section before scoring the letters and sets `forced_thinking_end`. Report capped decisions separately. Raw output concatenates generated text and the chosen letter, omitting runner-inserted delimiters and prefixes.
- Activations have shape (37, 2560) for Qwen3-4B. They are float16 hidden states at the final prefix token that predicts the action. Row 0 is the embedding, followed by model hidden states in Transformers order. Load with `numpy.load(path, allow_pickle=False)`.
- Game time includes inference and activation writes, including the first GPU warm-up when applicable. Model startup is timed separately.

## Original web game

For the original VAT protocol, start `python -m vat` in the environment and run `python play_qwen.py --seed pilot-001 --cost 2 --thinking` in a second terminal using the same interpreter. Omit `--thinking` for greedy direct replies. This mode uses the web server's JSON actions, including the guarantee. Its results live in `logs/` and `model_logs/`. Keep them separate from the four-variable letter task.
