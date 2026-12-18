# Qwen3-4B matched VAT results

> **Copied from branch `dev_boyuan_qwen` (commit 46509a2).** The runner (`run_sequencing.py`), `docs/qwen.md` and the 11 activation ZIPs (about 400 MB) live only on that branch, so links to them work there, not here. Fetch the activations with `git checkout origin/dev_boyuan_qwen -- results/qwen3-4b/activations` when needed. These games use an earlier bank (cap of 8 purchases) and do not pair with `generated/` by puzzle.

The [runner](../../docs/qwen.md) at commit 7bc71cd used the checked-in dataset generator from ee756a3. The main batch contains 100 orderings × 2 gates × 5 conditions. The pilot uses a separate set of 10 orderings. Within each gate and ordering, the same hidden function and input order are reused across conditions.

| File | Games | Decisions | Thinking | Sum of game times |
|---|---:|---:|---|---:|
| [full.jsonl](full.jsonl) | 1,000 | 2,484 | Off | 268.9 s |
| [pilot.jsonl](pilot.jsonl) | 100 | 247 | Off | 39.7 s |
| [pilot-thinking.jsonl](pilot-thinking.jsonl) | 1 | 1 | 256 tokens per turn | 28.1 s |

### Full batch

| Gate | Cost | Framing | Games | Mean purchases | Correct |
|---|---:|---|---:|---:|---:|
| and | 0 | neutral | 100 | 1.91 | 13.0% |
| and | 2 | gain | 100 | 0.00 | 13.0% |
| and | 2 | loss | 100 | 0.70 | 13.0% |
| and | 10 | gain | 100 | 0.00 | 13.0% |
| and | 10 | loss | 100 | 1.36 | 13.0% |
| and_or | 0 | neutral | 100 | 2.39 | 23.0% |
| and_or | 2 | gain | 100 | 0.00 | 23.0% |
| and_or | 2 | loss | 100 | 2.73 | 23.0% |
| and_or | 10 | gain | 100 | 0.94 | 23.0% |
| and_or | 10 | loss | 100 | 4.81 | 23.0% |

Qwen chose V2 and V3 on all 500 AND games and V0, V2 and V3 on all 500 AND_OR games. This yielded 180 correct guesses in 1,000 games. Accuracy reflects the frequency of those answers in the generated data. The fixed action labels and greedy choice rule are possible contributors.

The purchase counts varied by framing. At cost 10 on AND_OR, Qwen bought 4.81 rows on average with loss wording and 0.94 with gain wording. This is a descriptive comparison for these prompts and this model.

### Timing check

The first pilot game used AND, zero cost, neutral wording and one free observation. With thinking off it took 15.78 seconds including GPU warm-up. The median across all 100 was 0.218 seconds. The matched thinking run used 256 thinking tokens and reached the budget on 1 of 1 decisions. Treat it as one timing check. Startup is excluded. Hardware was an RTX 5070 Ti Laptop GPU with 12 GB of memory.

### Load the records

Each JSON line is a game. Join `task.run_id` to the generated runs. For analysis or oracle records, join on experiment ID, gate and cost. Group repeated observations by ordering. The first observation is free. Compare `net_reward - task.starting_balance` across prices to remove the constant payoff offset.

```python
import json
from pathlib import Path

games = [json.loads(row) for row in Path("results/qwen3-4b/full.jsonl").read_text().splitlines()]
first = games[0]["decisions"][0]
print(first["action"], first["action_probabilities"])
```

The decision probabilities are conditional on the legal letter choices. The model selected the highest logit among these labels. Fixed letter assignments can influence choices. Each record includes the prompt, generated output, parsed move, legal options, logits, probabilities, token counts and timing.

### Load decision activations

The 11 [activation ZIPs](activations/) open independently. Each decision has one NumPy array of shape `(37, 2560)` and dtype `float16` for the final prefix token predicting the action. No GPU or model weights are required.

- [pilot.zip](activations/pilot.zip) contains 247 arrays under `pilot/` and one timing check under `pilot-thinking/`. Use the matching JSONL file for each folder.
- The ten full ZIPs contain 2,484 arrays under `full/`. The filename gives the inclusive line numbers in [full.jsonl](full.jsonl), counting from 1. For example, [full-0001-0100.zip](activations/full-0001-0100.zip) covers the first 100 games.

Run this example from the repository root to read a decision without extracting the ZIP. Set `split` to `"full"`, `"pilot"` or `"pilot-thinking"`.

```python
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

root = Path("results/qwen3-4b")
split, line, decision_index = "pilot", 1, 0
rows = (root / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
decision = json.loads(rows[line - 1])["decisions"][decision_index]
start = (line - 1) // 100 * 100 + 1
archive = f"full-{start:04d}-{start + 99:04d}.zip" if split == "full" else "pilot.zip"
with ZipFile(root / "activations" / archive) as z:
    with z.open(f"{split}/{decision['activation_file']}") as f:
        values = np.load(f, allow_pickle=False)
print(values.shape, values.dtype)
```
