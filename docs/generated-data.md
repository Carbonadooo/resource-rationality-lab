# Generated VAT files

Run `python -m vat.dataset --config configs/dataset.json --output generated`.
The command creates `generated/pilot/` and `generated/full/`, each with 10 or 100
base experiment orderings, respectively. Both gates use the same ordering at each index.
The main bank uses a counterbalanced schedule, one free observation and up to
14 purchases. The separate letter bank uses random circuit assignments, eight purchases and the original run IDs. The offline Early stop baseline uses only revealed evidence.
No private evidence is added to the prompts or the run manifest.

## Files in each set directory

- `manifest.json` is public. Each item has `experiment_id`, `gate`, `experiment`,
  `initial_observations`, and `resolved_at_n0`. `experiment` is a 16-item permutation
  of four-bit input vectors. `initial_observations` contains the configured prefix as
  `{inputs, output}` records. The resolved flag says whether only one answer set is
  consistent after that prefix.
- `answer_key.json` is private. Its `catalog` lists all hypotheses, including all
  12 AND_OR functions. Each trial item has `experiment_id`, `gate`,
  `hidden_hypothesis`, `answer`, and `outputs`. For AND the hypothesis is a pair.
  For AND_OR it is `(a,b,z)` describing `(Xa AND Xb) OR Xz`. The answer is its set
  of three variable indices. Private `first_solvable_purchases` counts the earliest
  number of purchases making the answer unique, even beyond a shortened budget.
  `initial_evidence` is `resolved` for a unique answer, `uninformative` if no circuit
  was eliminated, or `partial` otherwise. Neither diagnostic is an agent input.
- `runs.json` contains one row per experiment, gate and cost/framing condition.
  Fields are `run_id`, `experiment_id`, `gate`, `cost`, `framing`,
  `initial_observations`, `max_purchases`, `reward_correct`, `reward_wrong`,
  `utility_per_bit`, `lambda_mode`, and formatted `payoff_text`. Every template states
  the number of optional observations available after the initial evidence.
- `analysis.json` stores records using the notebook names `observations_seen`,
  `beliefs`, `confidence`, `entropy_bits`, and `expected_next_gain_bits`. Belief
  dictionaries retain entries with zero probability. AND analysis uses the generalized
  analyzer and is tested against the notebook helper. For AND_OR, these fields are over
  the four answer sets, with `*_function` variants over the 12 underlying functions. The
  additional fields `eu_continue`, `eu_continue_scaled`, and `eu_stop` report the
  fixed lambda rule, the reward-scaled lambda rule, and zero stop utility.
  `lambda_mode` selects which lambda drives `eu_continue`. For AND_OR, notebook fields
  describe beliefs over the four answer sets. Function-level variants are named
  `beliefs_function`, `confidence_function`, `entropy_bits_function`, and
  `expected_next_gain_bits_function`, with `eu_continue_function` and
  `eu_continue_scaled_function`. Scaled lambda is reward_correct divided by
  log2(number of answer sets).
- `optimal_oracle.json` contains backward-induction nodes for each trial and cost.
  This oracle knows future inputs. The baseline notebook uses a separate hidden-order planner.
  Each node records `observations_seen`, `outcome_prefix`, `eu_observe`, `eu_stop`,
  `optimal_action`, and `expected_purchases` under the optimal continuation.
- `metadata.json` records the generation seed, per-gate count and run configuration.

The notebook helper's analysis records all 17 positions across the full ordering.
The multi-step oracle starts after `initial_observations` and allows at most
`max_purchases`. Manifest experiments remain identical across all condition runs.
Set `exclude_resolved_at_n0` to drop an experiment index from both gates if either
gate is already resolved. By default these rows remain flagged in the public manifest
and have matched runs. Metadata records how many input indices had either gate resolved
before filtering and how many resolved rows remain.

## Loader sketch for the harness

```python
import json
from pathlib import Path

root = Path("generated/full")
manifest = json.loads((root / "manifest.json").read_text())
runs = json.loads((root / "runs.json").read_text())
private = json.loads((root / "answer_key.json").read_text())  # trusted runner only
keys = {(x["experiment_id"], x["gate"]): x for x in private["trials"]}

trial = next(x for x in manifest["trials"] if x["gate"] == "and")
condition = next(x for x in runs["runs"] if x["experiment_id"] == trial["experiment_id"] and x["gate"] == trial["gate"])
visible_initial = trial["initial_observations"]
start = len(visible_initial)
inputs_to_reveal = trial["experiment"][start:start + condition["max_purchases"]]
answer_key = keys[(trial["experiment_id"], trial["gate"])]
# Reveal only answer_key["outputs"][i] after the harness chooses to buy input i.
```

The manifest and runs are public. Treat `answer_key.json`, `analysis.json`, and
`optimal_oracle.json` as private because full-sequence beliefs or oracle branches can
reveal the answer. Never pass private keys, future outputs, analysis, or oracle trees into the model prompt.
The prompt should receive only the selected run's framing and observations already revealed.
Never include unrevealed inputs or the full offline manifest in an active task.

Run with `--summary` to print mean optimal purchases by gate and cost and resolved trial counts.
