# Resource Rationality Lab

A research project on resource rationality in humans and language models: how information costs, available evidence, and wording affect decisions. The first environment extends a **Variable Attribution Task (VAT)** with sequential information purchases, configurable prices, and a guaranteed-payoff stopping option.

## Quick start

Run the app on your own computer, then open it in a browser. The same Python application runs on **Windows, Ubuntu, and macOS**.

### 1. Install the prerequisites

- **Python 3.10 or newer**. The app uses only the Python standard library: no `pip install`, virtual environment, model API key, or Node.js installation is needed to play.
- **Git** to clone and update this repository. Alternatively, download the ZIP from GitHub's **Code → Download ZIP** menu and extract it.
- A modern browser.

Check your tools before starting:

| Platform | Python check | Git check |
| --- | --- | --- |
| Windows (PowerShell) | `py -3 --version` | `git --version` |
| Ubuntu / macOS (Terminal) | `python3 --version` | `git --version` |

On Windows or macOS, install a current Python 3 release if needed. On Windows, the commands below use the Python launcher `py`; if your installation provides `python` instead, replace `py -3` with `python`. On macOS, use `python3` rather than assuming `python` is available.

On Ubuntu, Git and Python can be installed using the package manager:

```bash
sudo apt update
sudo apt install git python3
python3 --version
```

Confirm the reported Python version is at least **3.10**. An older Ubuntu release may provide an older Python version; install a supported Python version before continuing.

### 2. Get the project

Run these commands in PowerShell on Windows or Terminal on Ubuntu/macOS:

```sh
git clone https://github.com/Carbonadooo/resource-rationality-lab.git
cd resource-rationality-lab
```

If you downloaded a ZIP, open a terminal in the extracted folder containing `README.md` and `vat/` instead. All commands below must run from that project folder; no particular drive, username, or directory is required.

### 3. Start the app

**Windows — PowerShell**

```powershell
py -3 -m vat
```

**Ubuntu / macOS — Terminal**

```bash
python3 -m vat
```

Keep this terminal open while using the app. Open [http://127.0.0.1:8766](http://127.0.0.1:8766) in a browser on the **same computer**. Select **Task settings**, configure a task, and select **Start task**. Stop the server with **Ctrl+C** when finished.

The URL is local to each computer: sharing `127.0.0.1` does not give a teammate access to your running app. Each teammate should clone the repository and start their own instance. Hidden answers and unrevealed observations stay on that instance's server during play.

### Optional settings

If port 8766 is already in use, select another port. You can also choose a log folder:

```powershell
# Windows
py -3 -m vat --port 9000 --log-dir logs
```

```bash
# Ubuntu / macOS
python3 -m vat --port 9000 --log-dir logs
```

For these examples, open [http://127.0.0.1:9000](http://127.0.0.1:9000). Relative log folders are resolved from the directory where you start the app.

**Windows background launcher:** optionally run `.\start-local.ps1` from PowerShell. This Windows-only helper requires a working `python` command. It starts a hidden server, prints its URL and process ID, and writes runtime logs under `logs/runtime/`. Stop it with the printed `Stop-Process` command. If PowerShell blocks the script, use `py -3 -m vat` in a terminal instead. Ubuntu and macOS users should use `python3 -m vat`; the PowerShell helper is not needed.

**Remote Ubuntu machine:** run `python3 -m vat` on the remote machine, then use a second terminal on your own computer to forward the local port:

```sh
ssh -L 8766:127.0.0.1:8766 user@server
```

Replace `user@server` with your SSH destination and keep both sessions open. Open [http://127.0.0.1:8766](http://127.0.0.1:8766) on your own computer. The app itself continues to listen on loopback; this does not set up public hosting or a shared participant service.

### Working as a team

Agree on variable count, function, seed, free/total observations, trial price, payoffs, and wording before comparing runs. Set a distinct **Participant / model ID** for each participant or model. For a paired price comparison, reuse the same task settings and seed while changing only the fixed trial price.

Complete each task to save its JSON record in `logs/`, or use the JSON/CSV download buttons. Logs are local and ignored by Git, so teammates must share the exported records separately. There is no shared database or automatic model API runner yet.

To update a Git checkout, stop the server and run this from the project folder:

```sh
git pull --ff-only
```

Then restart with the command for your platform and refresh the page. A running server must be restarted to load Python changes. The Windows background helper reuses an existing server, so stop the old process before relaunching it after an update. Restarting loses unfinished games; complete and export them first.

### Troubleshooting

| Symptom | What to check |
| --- | --- |
| Python command not found | Verify your Python installation; on Windows try `python --version` if `py` is unavailable. On Ubuntu/macOS use `python3`. |
| `No module named vat` | Change into the extracted/cloned project folder containing `vat/`, then run the command again. |
| Browser cannot connect / `Failed to fetch` | Confirm the server terminal is still running and the browser URL uses the printed port. Reload after restarting the server. |
| Address/port already in use | Use `--port 9000` and open port 9000 in the browser. |
| Previous task is no longer in memory | The server restarted. Start a new task; completed files remain in `logs/`. |
| Browser blocks a download | Completed records are also saved as JSON in `logs/`. A browser attachment restriction was observed during manual testing. |

The implementation uses cross-platform Python APIs. Manual browser verification was performed on Windows; Ubuntu and macOS desktop/browser sessions have not been manually verified. The repository's automated CI runs on Ubuntu. The [historical verification record](docs/verification-2026-11-29.md) documents earlier checks and their limits.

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

**Model interface** opens by default. Copy the prompt into a model, then paste its action into the action field and select **Apply action**. Repeat after each purchase. Prompts include only revealed evidence and task rules; no reasoning trace is requested.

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

From the project folder:

**Windows**

```powershell
py -3 -m unittest discover -s tests -v
```

**Ubuntu / macOS**

```bash
python3 -m unittest discover -s tests -v
```

Contributors with Node.js installed can also check browser JavaScript syntax:

```sh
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
