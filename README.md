# Resource Rationality Lab

A research project on resource rationality in humans and language models: how information costs, available evidence, and wording affect decisions. The first environment extends a **Variable Attribution Task (VAT)** with sequential information purchases, configurable prices, and a guaranteed-payoff stopping option.

## Run locally

Requires **Python 3.10+**. No dependencies, model API, or API key required.

```powershell
cd D:\Documents\ChatGPT\huml\resource-rationality-lab
python -m vat
```

Open **http://127.0.0.1:8766**. Configure a task and start playing. Stop the server with Ctrl+C. An alternative port or log folder can be supplied:

```powershell
python -m vat --port 9000 --log-dir logs
```

On Windows, you can also launch a hidden background server:

```powershell
.\start-local.ps1
```

The launcher prints the URL and process ID, reuses an existing server on the same port, and writes runtime logs under `logs/runtime/`. It continues running when the launching terminal closes. Stop it with the printed `Stop-Process` command. Restart it after restarting Windows. For a detailed record of the latest checks, see [verification results](docs/verification-2026-11-29.md), including the browser download restriction observed during testing.

The server listens on loopback only. It is a local pilot tool, with no remote hosting or participant authentication. Hidden answers and unrevealed observations remain on the server during play; they are not sent as hidden HTML or a full client-side dataset.

## The game

1. There are **N binary candidate variables**, V0 through V(N−1). Exactly two generate the binary output Y through a disclosed Boolean function.
2. The active pair is sampled uniformly from all unordered pairs. In asymmetric functions, A is the lower-indexed variable and B is the higher-indexed variable.
3. A complete pool of trials is generated at task creation. Every input is an independent fair bit; trials are sampled with replacement and outputs are deterministic. A trial can repeat or fail to distinguish hypotheses.
4. Only the configured initial observations are free and visible. Each **buy** reveals the next trial in the fixed sequence and charges the fixed trial price. Future inputs and outputs are not previewed.
5. **Guess** submits the two active variable indices and ends the task. **Guarantee** accepts the guaranteed payoff and ends the task. Neither action can be reversed. Buying stops being available when the pool is exhausted; guessing and guarantee remain available.
6. **Net score = terminal payoff − sum of purchased trial prices.** Costs also apply when taking the guarantee. There is no wallet constraint; negative final scores are possible.

The UI labels the guaranteed option **Stop payoff (points)** and its action **Stop & take … pts**, showing the net amount after costs. It is a terminal reward for stopping without a guess, not an initial balance. API fields and the model prompt retain the existing guaranteed-payoff terminology.

Defaults: 6 variables, XOR, 40 total observations, 4 free observations, 2 points per paid trial, 100 for a correct pair, 0 for an incorrect pair, and 25 guaranteed points.

The default demonstration seed, `pilot-002`, was chosen to leave four possible pairs after the free observations, so the opening decision includes useful uncertainty. For experiments, choose a seed list in advance rather than selecting tasks after seeing their outcomes.

### Configuration

| Setting | Supported values |
| --- | --- |
| Candidate variables | 3–16 |
| Total observations | 1–256 |
| Initial free observations | 0 through total observations |
| Boolean function | All ten functions that depend on both inputs: AND, A AND NOT B, NOT A AND B, NOR, OR, A OR NOT B, NOT A OR B, NAND, XOR, XNOR |
| Price per trial | One nonnegative price, fixed for the entire task |
| Payoffs | Configurable correct, incorrect, and guaranteed payoffs |
| Wording | Neutral or investment wording for the purchase option |
| Seed | Reproducible task and potential observation sequence |
| Participant/model ID | Recorded in exports, never used to generate evidence |

All prices and payoffs support two decimal places. Accounting uses decimal arithmetic. The fixed price per trial is disclosed, including in the model prompt. Changing prices during an active game is not allowed; configure a new task instead.

The **same seed, variable count, and function** reproduce the same hidden pair and evidence sequence regardless of prices, payoffs, wording, or participant ID. Increasing total observations preserves the existing prefix. This makes paired comparisons possible. Different stopping times can still lead to different observed histories.

### What is and is not a replication

The task is inspired by [Hu, Roshan, & Varma, *Are More Tokens Rational? Inference-Time Scaling in Language Models as Adaptive Resource Rationality* (2026)](https://arxiv.org/abs/2602.10329), especially its active-variable-pair task and ten bivariate Boolean functions.

This is an independently implemented extension, not a copy of the authors' code or an exact reproduction of their stimulus generator. In this pilot the selected function is explicitly disclosed. Trials are IID rather than rejection-sampled to guarantee uniqueness or balance columns. A finite pool can therefore leave several pairs consistent with all observations. After stopping, the result reports ambiguity and the consistent pairs, while rewards are always determined by the actual hidden pair. Do not interpret a wrong guess on ambiguous evidence as proof of irrationality.

The wording conditions are provisional materials for testing the software. Only the purchase heading, description, and button phrasing change; numerical rules and evidence generation are shared. Validate wording equivalence and comprehension before formal experiments.

## Working with language models

Expand **Model interface**. Copy the prompt into a model, then paste its action into the action field and select **Apply action**. Repeat after each purchase. Prompts include only revealed evidence and task rules; no reasoning trace is requested.

```json
{"action":"buy"}
```

```json
{"action":"guess","pair":[0,3]}
```

```json
{"action":"guarantee"}
```

Indices are zero-based. Pair order is ignored. Select exactly two different variables.

### Local JSON API

The environment is also reusable without the UI:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/options` | Functions and defaults |
| POST | `/api/new` | Create task from a configuration object; returns its ID and public state |
| GET | `/api/state?id=UUID` | Retrieve revealed evidence and current state |
| POST | `/api/action` | Body: `{"id":"UUID","move":{"action":"buy"}}` |
| GET | `/api/export?id=UUID` | Completed task JSON, including the answer and complete potential pool |
| GET | `/api/export?id=UUID&format=csv` | Completed task decision rows |

Example configuration body:

```json
{
  "variables": 6,
  "function": "XOR",
  "total_trials": 8,
  "initial_trials": 3,
  "cost": 2,
  "seed": "paired-task-001",
  "wording": "neutral"
}
```

Omitted settings use the defaults. Only fixed prices are supported; legacy `price_mode`, `increment`, and `custom_prices` fields are rejected. Configuration and actions are validated server-side. This API is intended for trusted local clients; knowing the researcher-supplied seed and generator permits reconstruction of a task. The app is not an adversarial examination system.

## Records and analysis

Current JSON exports use schema version 2: the per-trial price is `config.cost`, with no price sequence. CSV records use a `cost` column. Existing version 1 log files are preserved without rewriting.

Completed tasks are automatically saved to `logs/<task-id>.json`, ignored by Git. Download buttons also export JSON and CSV. JSON includes configuration, creation/completion times in UTC, fixed trial price, visible evidence at stopping, full potential evidence pool, hidden pair, selected pair, correctness, gross/net reward, ambiguity, and all accepted actions. Each action records pre/post evidence counts, timestamp, and cumulative cost; purchases also record their price and new trial. CSV contains one row per accepted decision and the task's terminal result.

Active tasks are held in server memory. Browser reload resumes the last task while the server is running. Restarting the server loses active sessions; completed JSON files remain. Starting another task does not automatically finish or save an unfinished one. The current UI does not reopen old log files. No external analytics or cloud storage is used.

**Not implemented yet:** an exact Bayesian metalevel policy, regret calculations, batch model API runners, and statistical analysis. The current implementation provides the environment and records those later stages need. A future optimal policy must integrate over *unseen* possible observations rather than read the pre-generated hidden suffix.

## Tests

```powershell
python -m unittest discover -s tests -v
node --check vat/web/app.js
```

Tests cover function definitions, reproducible paired conditions, evidence gating, fixed pricing and rejection of variable-price settings, exact accounting, all terminal choices, ambiguity, action/configuration rejection, and HTTP exports with automatic log persistence.

## Layout

```text
vat/
  engine.py       Seeded task generation, validation, transitions, records
  server.py       Loopback HTTP server and JSON/CSV API
  web/
    index.html    Task setup and interaction UI
    style.css     Responsive layout
    app.js        Public-state rendering and model-action interface
tests/
  test_vat.py     Environment and HTTP integration tests
```
