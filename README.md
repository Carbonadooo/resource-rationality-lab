# Resource Rationality Lab

This **Human and Machine Learning** course project studies how the price of evidence affects a large language model’s decision to buy another observation, guess which two variables determine the output, or stop for a fixed payoff. We also test whether changes in prompt wording or task-irrelevant context affect that choice when the evidence, price, and payoffs stay the same.

## Qwen3.5-9B Thinking B | 1,000 games

[Download the complete dataset and replay script](results/qwen35-9b/qwen35-thinking1000-B-accuracy-44.7pct.zip)

**447/1,000 correct (44.7%)** across the full bank, with 250/500 correct on AND and 197/500 on AND-OR. Each of 100 evidence orderings appears under both gates and all five price and framing conditions. A correct guess matches the full set of active variables. This is full-bank accuracy, including games used to choose the settings.

Join `games.csv` to `turns.csv` by `run_id` and sort by `step` to follow all 2,336 decisions. The archive includes the prompts, generated reasoning, actions, settings and replay instructions.

<details>
<summary>Earlier Qwen3.5-9B experiments</summary>

## Qwen3.5-9B · Thinking on, 100 sequential games

[Download the Thinking dataset and reproduction scripts](results/qwen35-9b/qwen35-thinking100.zip) (1.9 MB). Join `games.csv` and `turns.csv` by `run_id` and sort by `step` to follow each prompt, generated reasoning trace and final JSON action.

**27/100 correct** (AND 14/50, AND_OR 13/50). All 150 actions were legal, with 50 purchases and 100 guesses. In 51 games the evidence ruled out at least one answer at the time of guessing. The model chose a consistent answer in 49 of those games.

The run used the same assignments and opening prompts as the Thinking Off run below. Temperature was 1.0, top-p 0.95, top-k 20 and presence penalty 1.5. Each decision allowed 16,384 tokens. Thinking reached its 14,336-token limit in 135 decisions. The model then selected a legal JSON action in a separate decoding step. The token budgets and output formats differ across runs, so the comparison cannot isolate the effect of Thinking.

To reproduce, copy the archive's `reproduce/*.py` files into `logs/` at the repository root. Run the two setup commands below, then `python -u logs/think100.py`. The archive includes the exact settings and field definitions.

## Qwen3.5-9B · Thinking off, 100 sequential games

[Scores](results/qwen35-9b/full100/results.csv) · [Settings](results/qwen35-9b/full100/settings.json) · [Prompts, replies and actions](results/qwen35-9b/full100/turns.csv.gz)

**23/100 correct** (AND 10/50, AND_OR 13/50). All 156 decisions were legal, with 56 buys and 100 final guesses. The model used every possible answer set but often picked the first listed guess, choosing `0 1` on 28/50 AND games and `0 1 2` on 22/50 AND_OR games.

`--full100` samples one of ten conditions per ordering from the 1,000-game full bank, with ten games per gate and price/framing combination (seed 42). One row is free. A correct set earns 20 points, a wrong set 0, plus the unused value of up to 14 purchases.

The runner uses Ethan’s numeric table and payoff wording, asks for an explanation and lists legal actions. Qwen3.5-9B Q5_K_M samples with thinking off, temperature 1, top-p 0.95, top-k 20 and presence penalty 1.5. The decoder structures the text into evidence, points and rationale, then a JSON action. In two turns the explanation hit 8,192 tokens. The model got up to 32 more tokens for the action alone (`length+stop`, counted under `forced_answers`). One other reply left its rationale field blank.

Run from the repository root with Python 3.12. Tested on Windows with NVIDIA.

```sh
python -m vat.dataset --config configs/dataset.json --output generated
python -m vat.setup_qwen35
python -m vat.run_qwen35 --full100
```

Use `--parallel 1` for less VRAM (default 6). Samples can vary with hardware and batching. New scores and raw logs go to `data/qwen35-9b/full/analysis100/`. The archived settings preserve the original source hashes from `c136003` and the local script now integrated into the runner. To inspect the published traces, decompress `turns.csv.gz` and join by `run_id`. Candidate counts and guess consistency were computed after play.

<details>
<summary>Earlier six-game smoke test on full-000</summary>

[Six correct](results/qwen35-9b/results.csv) on a single ordering with a 16,384-token budget and free-form output. One multiline JSON reply was scored on replay after a parser fix. Reproduce after setup with these commands.

```sh
python -m vat.run_qwen35 --split full --experiment-id full-000 --cost 2 --framing gain --parallel 2
python -m vat.run_qwen35 --split full --experiment-id full-000 --cost 2 --framing loss --parallel 2
python -m vat.run_qwen35 --split full --experiment-id full-000 --condition all16 --parallel 2
```

</details>

</details>

## Run locally

Install Python 3.10 or newer and Git, then run these commands in a terminal.

```sh
git clone https://github.com/Carbonadooo/resource-rationality-lab.git
cd resource-rationality-lab
```

| Platform | Start the game |
| --- | --- |
| Windows | `py -3 -m vat` |
| Ubuntu / macOS | `python3 -m vat` |

Keep the terminal open and visit [http://127.0.0.1:8766](http://127.0.0.1:8766) in your browser.

## How to play

1. Open **Task settings** and click **Start task** to play with the defaults.
2. Read the rule above the evidence table. Each row shows the inputs and the resulting Y. Look for a pair of variables that produces the observed Y under that rule.
3. Start with an empty evidence table. You can buy the first or next row at the displayed fixed price, select two variables and submit your guess, or choose **Stop & take** for the displayed score.

**Final score** = payoff for a correct guess, incorrect guess, or stopping − total spent on evidence.

To play with a language model, use **Copy prompt** in **Model interface**, send the prompt to the model, then paste its JSON reply and click **Apply action**. Repeat if the model buys evidence.

## Sequential VAT notebook

`notebooks/VAT-sequencing.ipynb` generates 100 distinct orderings of all 16 binary inputs for four variables using seed 42. Each ordering contains each input once. The seed and generation parameters determine the sequences independently of payoffs, wording, and participant IDs.

The analysis uses a noiseless AND circuit with a uniform prior over the six hidden pairs. It reports posterior confidence, entropy in bits, and expected entropy reduction averaged uniformly over the unused inputs. Its worked example compares the expected information gain from one more observation, valued in utility units, with the observation cost. It also reports a running score.

## Connect a model

Start the local server, then call the function below from your model client. Supply a `call_model(prompt)` function that sends the text to your provider and returns the raw JSON reply as a string. Each active state contains the exact text shown by **Copy prompt** in `model_prompt`, including all evidence revealed so far.

```python
import json
from urllib.request import Request, urlopen

def post(path, body):
    request = Request("http://127.0.0.1:8766" + path, data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request) as response:
        return json.load(response)

def play(call_model, config):
    state = post("/api/new", config)
    while state["status"] == "active":
        move = json.loads(call_model(state["model_prompt"]))
        state = post("/api/action", {"id": state["id"], "move": move})
    return state["id"], state["result"]["net_reward"]

# Example: play(call_model, {"participant": "model-name", "seed": "pilot-002",
#                            "cost": 2, "wording": "neutral"})
```

Valid replies are `{"action":"buy"}`, `{"action":"guess","pair":[0,3]}`, and `{"action":"guarantee"}`. A completed game is saved to `logs/<task-id>.json`. For paired runs, reuse the seed and task settings and change one condition at a time: `cost`, or `wording` (`neutral` / `investment`).

## Bayesian baseline

Run `python3 -m vat.oracle logs/<task-id>.json` on a completed web game (Windows: `py -3 -m vat.oracle logs/<task-id>.json`). Replace `<task-id>` with the saved filename's ID. For each decision, the report gives the pair probabilities, expected points for each action from that step onward, and points lost relative to the best action.

New games use 6–16 variables. The default shuffles all 64 six-bit rows. Each purchase reveals one distinct row from the hidden order. A shorter pool uses the first rows of the same shuffle. The hidden pair is uniform over all pairs and the function is known.

Use `--opening` in place of the filename to evaluate the default game before the first purchase. The exact policy compares guessing, stopping, and buying under uniform sampling without replacement. Larger tasks with many plausible pairs can take substantially longer. Earlier fixed-price logs are scored under their original sampling rules.

## Unattended Qwen3-4B runs (WSL)

Generate the matched dataset as described below. With the local Ollama user
service and `qwen3:4b` installed, launch from the repository root.

```sh
./run-experiments.sh
journalctl --user -fu vat-qwen
```

The first command starts Ollama and schedules all 1,000 full conditions as a
background user service. The second follows progress. Ctrl+C stops following
the log. Keep WSL and the user session running and prevent the laptop from
sleeping. Stop the batch with `systemctl --user stop vat-qwen`. Repeat the same
launch command to resume after interruption. Only one launcher job runs at a time.
For foreground execution with Ollama already running, use
`python3 -m vat.run_local` on Linux with the same options.

- `./run-experiments.sh --split pilot` runs the separate 100-condition pilot.
- Add `--limit 10` to process ten unfinished conditions. Remove it to finish the bank.
- Experimental `--think` uses a separate output directory and budget forcing
  (see below). Set the reasoning budget per decision with `--think-budget N`
  (default 4,096). Larger GPUs should use more; see
  [RUN_QWEN_THINKING.md](RUN_QWEN_THINKING.md).
- Use `--output PATH` for a fresh batch if changing settings or code.

The default directory is `data/qwen3-4b/full/direct/`. The split and mode
change to `pilot` and `think` when selected. Each batch's `results.csv` and
`settings.json` are committed. Per-decision `runs/` and `reasoning/` files stay
local and are ignored by Git.

- `results.csv` has one row per completed condition, refreshed every ten runs
  and on normal exit. Join by `run_id` or compare paired conditions by
  `experiment_id` and `gate`. `purchases` excludes the free prefix. `correct`
  scores the exact unordered set. `net` is answer reward minus spending, as in
  the baselines. `score` also includes the maximum unspent allocation (cap × cost).
- `runs/<run_id>.json` checkpoints each action, prompt, timestamp, token counts
  and duration. The final result includes private diagnostic fields. Keep these
  files out of model inputs. A restart rebuilds the CSV from these checkpoints.
- `reasoning/<run_id>.json` keeps every model reply for the run, including
  truncated, malformed and retried attempts. Each attempt stores the prompt,
  its `status`, the generated reasoning (`thinking`), the final answer text
  (`content`), Ollama's `done_reason`, token counts, durations in nanoseconds,
  and parallel `tokens`, `logprobs` and `top_logprobs` lists (top 5 per token).
  Tokens cover reasoning, then the answer. Ollama omits the think tags, so the
  list is two or three tokens shorter than `generated_tokens`. `thinking_tokens`
  counts the leading reasoning tokens. Each decision in `runs/` records its
  `attempt` index. These files contain no answers or unrevealed rows.
  A thinking attempt is about 0.5 MB.
  Log probabilities appear to reflect the model's distribution before the
  structured-output constraint (alternatives can include illegal tokens such as
  switch `4`). Treat them as relative preferences, not calibrated confidence.
  Generated reasoning is behavioral evidence and may not faithfully describe
  the model's internal computation.
- `settings.json` pins model digest, Ollama version, GPU and driver, decoding
  options and hashes of the bank and runner. The runner rejects incompatible resumes.
- `failures.jsonl` records malformed or truncated replies when present. They
  remain unscored and pending for the next launch. Check the final completed
  count in the journal. Persistent connection failures stop the batch after retries.

Each decision is a fresh local request with only the task rule, payoff wording,
budget and revealed rows. Structured output allows a purchase while budget
remains or any legal switch set. The model receives no feedback about prior
scores. The default uses temperature zero, seed 42, thinking off, 4,096 context
tokens and a 128-token reply limit. The model seed is independent of task
generation. Fixed settings do not guarantee identical outputs across hardware
or runtime versions, so run every thinking batch on one machine.

Thinking mode uses Qwen3's recommended sampler (temperature 0.6, top_p 0.95,
top_k 20, seed 42) with a context of the budget plus 1,024 tokens. If the
reasoning exhausts the budget before an answer, the runner closes it and asks
for the answer in a second request that continues from the truncated reasoning
with a short note to answer now (budget forcing). Forced decisions are scored
but flagged: each decision has `forced`, `results.csv` has `forced_answers`,
and the reasoning file stores the second request under `forced`. Report the
forced rate with accuracy and compare forced and natural answers separately.

### Full-information reasoning baseline

From the repository root in WSL, run `./run-reasoning.sh` for the 20 pilot
puzzles or `./run-reasoning.sh --split full` for all 200 full puzzles.
The launcher starts Ollama and prints progress in the current terminal.
Repeat the command to resume. Use `--limit 2` to try two unfinished puzzles.

Each puzzle presents all 16 rows in its original order for free. The model
makes one forced guess. There is no purchase decision or repeated gain/loss
condition. Switch labels and direct decoding match the local pilot (thinking
off, temperature 0, seed 42). Score the exact switch set irrespective of OR
role, with the bank's correct and wrong rewards and zero spending.
Use accuracy as the primary measure. The shared CSV field `capped` is always
true because this control allows zero purchases.

Results go to `data/qwen3-4b/<split>/all16/results.csv`, alongside settings
and individual run records. Match to the purchase experiment by `split`,
`experiment_id` and `gate`. Each baseline result has its own run ID and
corresponds to five purchase conditions for the same puzzle.

For thinking mode, run `./run-reasoning.sh --think` for the pilot or
`./run-reasoning.sh --think --split full` for the full bank.
Results go to `data/qwen3-4b/<split>/all16-think/results.csv`.
The prompts, evidence, scoring and seed stay the same. This mode uses the
thinking sampler and budget forcing described above, with a default budget of
7,168 reasoning tokens (`--think-budget N`). Comparisons with direct mode
therefore also reflect different sampling and token budgets. Report the
forced rate with accuracy.

### Plain-sentence encoding

Add `--encoding sentences` to either runner to show the same evidence as
English sentences instead of a 0/1 table, for example "Switches one and three
are activated, switches two and four are not, and the activator is on." Switches
are named one to four in the rule, the evidence and the answer choices
(`guess one three`). Guesses are mapped back to indices 0–3 before scoring.
Puzzles, row order, payoffs, seed and decoding options are unchanged, so results
pair with the default by `experiment_id`, `gate`, `framing` and `cost`. Run IDs
are hashed with the encoding, and results go to directories with a `-sentences`
suffix, such as `full/direct-sentences/` or `full/all16-sentences/`. The default
`digits` encoding reproduces the original prompts exactly.

## Human play in the terminal

Generate the bank (see below), then from the repository root run:

```sh
python3 -m vat.play_human --participant P01
```

- **Same task as the models.** Players see the model's prompt without the JSON reply
  instruction, and type `b` to buy or switch numbers such as `0 2` to guess.
  Guesses need confirmation. Scoring and the results columns match the Qwen
  runs, with `model` set to `human` and an added `participant` column. Results
  join to model runs by `run_id`.
- **One condition per puzzle.** A player sees each puzzle once, so earlier games
  cannot reveal later answers. Conditions rotate within each gate for balance
  (each block of five puzzles covers all five price and framing conditions),
  and games are shuffled. Assignment and order depend only on the participant
  ID; puzzle generation is unchanged. Price and framing effects are therefore
  between puzzles within a player, unlike the models' within-puzzle comparison.
- **No feedback.** Like the models, players learn no scores during the session.
- **Saved as you go.** Each decision is checkpointed. Ctrl+C pauses; rerun the same
  command to resume. `--limit N` plays N games per sitting. The pilot has 20
  games and the full split (`--split full`) has 200. `--encoding sentences` uses
  the sentence wording.
- **Privacy.** Results go to `data/humans/<split>/<participant>/`, which Git
  ignores. Use pseudonymous IDs and share results deliberately. Players should
  not open that folder, since `runs/` stores private diagnostics.

## Notebook format and matched VAT dataset

The offline study uses four switches. AND puzzles ask for the two real switches,
and AND_OR puzzles ask for all three real switches. Generate the matched
puzzles and verify the project from the repository root.

```sh
python -m vat.dataset --config configs/dataset.json --output generated
python -m unittest discover -s tests -v
node --check vat/web/app.js
```

The command writes separate `generated/pilot/` and `generated/full/` datasets. Defaults are
10 and 100 distinct input orderings per set. For each ordering, both gates share the same
16-vector permutation. Three costs yield five conditions per gate and experiment: neutral
at cost 0, gain and loss framing at costs 2 and 10. This gives 1000 full runs and 100 pilot
runs. All run parameters stay outside the base experiment sequence.

### Evidence and circuit assignment

The main design offers one free observation and 14 optional purchases. For the
noiseless four-switch task, different AND answers can agree on at most 12 of the
16 input rows. Different AND_OR answers can agree on at most 14. The fifteenth
observation therefore guarantees a unique causal switch set in either gate.
No one is required to buy all 14 observations.

Input order remains a uniform permutation without replacement (full seed 42,
pilot seed 8675309). A separate seeded schedule shuffles complete circuit cycles
and a randomly relabeled remainder across all orderings. This gives 16 or 17
instances per AND answer, 25 per AND_OR answer, and 8 or 9 per AND_OR circuit
in the 100-item bank. Each switch appears in 50 AND answers and takes the OR
role 25 times. Balance applies before optional exclusions. A schedule depends
on the gate, seed and bank size. Price, reward, wording and participant identity
never enter either draw. Use a fresh decision context per puzzle. The planners
use a uniform marginal circuit prior and do not track past answers across a bank.

Both gates use `generalized_analyze`. For AND, tests verify its records match the notebook helper.
Records retain `observations_seen`, `beliefs`, `confidence`, `entropy_bits`, and
`expected_next_gain_bits`. Belief dictionaries retain zero-probability hypotheses.
For AND_OR, these fields describe beliefs over the four possible answer sets, while the
`*_function` fields describe beliefs and information gain over the 12 underlying functions.
`eu_continue` uses the configured lambda mode, `eu_continue_scaled` always uses
reward_correct / log2(answer-set count), and `eu_stop` is zero.

The separate multi-step oracle knows the future input order. It starts after the initial observations and considers
at most the configured purchase cap. Its tree reports EU(observe), EU(stop), and optimal
action for every reachable observation prefix. Each node also records `expected_purchases`
under its optimal continuation. `resolved_at_n0` flags experiments where
the relevant-variable answer is already determined. They remain by default. Set
`exclude_resolved_at_n0` to filter them from both gates when either gate is resolved.

For each set, `manifest.json` has public experiment inputs and initially revealed
observations. `answer_key.json` privately stores hidden functions and full outputs.
`runs.json` contains per-run cost, framing, reward settings, lambda, initial count, cap,
and formatted payoff text. `analysis.json` preserves the notebook's per-observation records
and adds fixed and reward-scaled lambda EU fields. `optimal_oracle.json` stores private multi-step trees.
`metadata.json` stores seed and configuration. See [generated data field guide](docs/generated-data.md)
for every field and a harness loader example.

The default reward is 20 correct and 0 wrong. Gain and loss prompts have identical
payoffs for each number of observations taken. At cost c and cap M both yield
answer reward + M*c − c*n. Only the initial outputs appear in the public manifest.
The engine and server remain unchanged. Run with `--summary` to print optimal purchase means
and resolved trial counts.

## Offline stopping baselines

Run [baseline-heuristics.ipynb](notebooks/baseline-heuristics.ipynb) with Python,
pandas and Matplotlib. The offline sweep uses 0, 0.5, 1, 2, 3, 5
and 10 points per purchase without duplicating gain and loss variants.
The generated study conditions remain 0, 2 and 10. With the 14-purchase cap
the corresponding paid loss endowments or maximum gain bonuses are 28 and
140 points. A separate full-information control forces all 16 rows at zero cost.

The baseline planner sees only revealed evidence and averages over remaining
inputs without replacement. It aggregates circuit probability by causal switch
set. Myopic compares the expected reward for guessing now with the expected
reward for guessing after one more observation, minus its cost. It repeats
that comparison after every purchase. Optimal plans through the cap.
Both stop on utility ties. Scaled EIG values a bit at the answer
reward difference divided by log2 of the number of answer sets. Confidence
and stop EU refer to the best answer given that prefix, excluding sunk costs.

For MAP policies, `credit` is 1 divided by the number of tied best answers
if the truth is among them, otherwise zero. A uniform blind guess receives
chance credit. External agents receive their actual binary result. The primary
score `expected_net` uses this credit times the reward difference, plus the
wrong-answer reward, minus cost times purchases. This removes the framing
endowment. The separate `guess`, `correct` and `net` fields preserve a single
realization, with seeded uniform tie draws shared across prices and policies
at the same prefix. Use actual outcomes for human and model submissions.
`answer_probability` is the posterior probability of the submitted answer.
Zero means the revealed rows already ruled it out.

`evaluate(..., replays={label: {(experiment_id, gate, cost): (purchases, guess)}})`
scores recorded decisions, such as the local Qwen runs, at the same states as
the policies. Prices without a record are skipped. Records that do not match
the bank raise an error. `notebooks/baseline-heuristics.ipynb` replays every
complete batch in `data/qwen3-4b/<split>/` this way. Gain and loss framings
become separate policies sharing the neutral zero-price condition.

Regret adds the conditional expected loss of each decision along the observed
path. Each buy or stop is compared with the optimal action at that state.
The inference component is the reward difference times the gap between
MAP confidence and the probability of the submitted answer. This is distinct
from subtracting realized scores on a finite sample. Report accuracy, net
points, regret and mean purchases by gate. Keep medians descriptive and use
mean purchases for the supplementary Pareto comparison at each price.

### Early stopping after two uninformative observations

The Early stop baseline compares the full probability distribution over real
switch sets before and after each revealed observation. An unchanged distribution
increments a counter. Any change resets it, even if the most likely answer
retains the same probability. The free first observation counts against the
uniform-circuit prior. For AND_OR, several circuits can imply the same switch
set, so learning only about circuit roles need not change the answer odds.

Submit a MAP answer after two consecutive unchanged observations, as soon
as the answer becomes certain, or at the purchase cap, whichever comes first.
This rule ignores price and has no fitted confidence floor. It measures
recent evidence. Zero EIG instead asks whether the next observation is
expected to be informative. The fixed confidence thresholds remain separate.

### Evidence diagnostics

The [dataset tests](tests/test_dataset.py) verify the solvability bound
and the first purchase count that identifies a unique answer on every
pilot and full puzzle. Difficulty is zero if the initial evidence solves it. Analyze natural frequencies in bands of 0, 1–2, 3–5, 6–8 and 9–14 without
selecting tasks on difficulty. Separate reaching the cap from still having
multiple answers there. Difficulty and initial evidence labels are private
diagnostics and never enter decisions or prompts. On the balanced pilot the
myopic and optimal policies differ on 9 of 10 AND items at cost 3 and 7 of 10
AND_OR items at cost 2. They agree at costs 5 and 10 in both gates.
