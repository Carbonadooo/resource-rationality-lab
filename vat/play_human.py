"""Play the matched VAT bank in the terminal. Every decision is saved as you go.

Each puzzle is played once, under one of its price and framing conditions, so
earlier games cannot reveal later answers. Conditions rotate within each gate
for balance. Assignment and order depend only on the participant ID, so a
session can be stopped with Ctrl+C and resumed with the same command.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from . import run_local as local

INTRO = """
Variable Attribution Task
=========================
Four switches (numbered 0 to 3) feed a hidden circuit that sets an output Y to
0 or 1. Some switches are "active": they control Y, the others do nothing.
Each game states the circuit's rule and shows rows of switch settings with the
output Y they produced. Work out which switches are active.

  AND games:    Y = Xa AND Xb          -> Y is 1 only when both active switches are 1.
  AND_OR games: Y = (Xa AND Xb) OR Xz  -> Y is 1 when switch z is 1, or when a and b are both 1.

You may reveal ("buy") more rows before guessing, up to a limit. Each game states
its own points for correct answers and for rows. A guess ends the game.
Answers are not shown during the session. Your choices are saved after every step.

Press Ctrl+C at any time to pause. Run the same command later to continue.
"""


def rank(*parts):
    """Stable pseudo-random number from the participant ID and labels."""
    return int(sha256(":".join(map(str, parts)).encode()).hexdigest(), 16)


def assign(runs, participant):
    """Pick one condition per puzzle, rotating conditions within each gate, in a shuffled order."""
    puzzles = {}
    for run in runs:
        puzzles.setdefault((run["experiment_id"], run["gate"]), []).append(run)
    conditions = sorted({(r["cost"], r["framing"]) for r in runs})
    if any(len(v) != len(conditions) for v in puzzles.values()):
        raise ValueError("Every puzzle needs one run per condition")
    chosen = []
    for gate in sorted({g for _, g in puzzles}):
        offset = rank(participant, "offset", gate) % len(conditions)
        for i, eid in enumerate(sorted(e for e, g in puzzles if g == gate)):
            cost, framing = conditions[(i + offset) % len(conditions)]
            chosen.append(next(r for r in puzzles[eid, gate] if (r["cost"], r["framing"]) == (cost, framing)))
    return sorted(chosen, key=lambda r: rank(participant, "order", r["experiment_id"], r["gate"]))


def instructions(choices, encoding):
    """Replace the model's JSON instruction with a plain rule summary and keyboard instructions."""
    size = len(choices[-1].split()) - 1
    if size == 2:
        rule = "In plain terms: Y is 1 only when both active switches are 1."
        example = "one three" if encoding == "sentences" else "0 2"
    else:
        rule = ("In plain terms: Y is 1 when the OR switch is 1, or when both AND switches are 1. "
                "Name all three active switches; you do not need to say which is which.")
        example = "one two four" if encoding == "sentences" else "0 1 3"
    lines = [rule]
    if "buy" in choices:
        lines.append("Type b to buy one more row.")
    lines.append(f"Type the {size} active switches to guess, separated by spaces "
                 f"(format only, not a hint: {example})")
    return "\n".join(lines)


def normalize(raw, choices, encoding):
    """Map typed input to a legal action, or None. Sentence mode also accepts 1–4."""
    raw = raw.strip().lower()
    if raw in ("b", "buy"):
        return "buy" if "buy" in choices else None
    names = local.labels(encoding)
    words = [w for w in re.findall(r"[a-z]+|\d", raw) if w != "guess"]
    if encoding == "sentences":
        words = [names[int(w) - 1] if w.isdigit() and 1 <= int(w) <= 4 else w for w in words]
    if not words or any(w not in names for w in words) or len(set(words)) != len(words):
        return None
    action = "guess " + " ".join(names[i] for i in sorted(names.index(w) for w in words))
    return action if action in choices else None


def human(read=input, write=print):
    """Build an agent that shows the shared prompt and reads a confirmed action."""
    def agent(prompt, choices, settings):
        encoding = settings.get("encoding", "digits")
        write("\n" + "-" * 72)
        write(prompt.split("Reply with a JSON object")[0].rstrip())
        write("\n" + instructions(choices, encoding))
        start, timestamp = time.monotonic_ns(), datetime.now(timezone.utc).isoformat()
        entries = []
        while True:
            raw = read("> ")
            entries.append(raw)
            action = normalize(raw, choices, encoding)
            if action is None:
                write("Not a valid choice. " + instructions(choices, encoding))
                continue
            if action == "buy" or read(f"Submit {action}? This ends the game. [y/N] ").strip().lower() in ("y", "yes"):
                break
        elapsed = time.monotonic_ns() - start
        trace = dict(timestamp=timestamp, done_reason="human", thinking="", content=action,
                     entries=entries, response_ns=elapsed)
        return dict(action=action, timestamp=timestamp, prompt_tokens=None, generated_tokens=0,
                    thinking_tokens=0, duration_ns=elapsed, trace=trace)
    return agent


def session(bank, out, participant, encoding="digits", split="pilot", limit=None, read=input, write=print):
    """Play unfinished assigned games, refreshing results.csv after each one."""
    files = {n: (bank / f"{n}.json").read_bytes() for n in ("manifest", "answer_key", "runs")}

    def index(name):
        return {(t["experiment_id"], t["gate"]): t for t in json.loads(files[name])["trials"]}

    trials, keys = index("manifest"), index("answer_key")
    runs = assign([local.encoded(r, encoding) for r in json.loads(files["runs"])["runs"]], participant)
    settings = dict(model="human", participant=participant, split=split, think=False, encoding=encoding,
                    options=dict(seed=None), assignment="one condition per puzzle, rotated within gate",
                    bank_sha256={n: sha256(v).hexdigest() for n, v in files.items()},
                    runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    shared_sha256=sha256(Path(local.__file__).read_bytes()).hexdigest())
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        local.lock_batch(lock)
        meta = out / "settings.json"
        if meta.exists() and json.loads(meta.read_text()) != settings:
            raise SystemExit("This participant's saved session used different code or puzzles. "
                             "Use a new --participant ID or --output folder.")
        local.save(meta, settings)
        (out / "runs").mkdir(exist_ok=True)
        rows, pending = [], []
        for run in runs:
            path = out / "runs" / (run["run_id"] + ".json")
            saved = json.loads(path.read_text()) if path.exists() else {}
            (rows if "result" in saved else pending).append(saved.get("result") or (path, run))
        write(INTRO)
        write(f"Participant {participant}: {len(rows)} of {len(runs)} games complete.")
        agent = human(read, write)
        try:
            for path, run in pending[:limit]:
                write(f"\n=== Game {len(rows) + 1} of {len(runs)} ===")
                pair = run["experiment_id"], run["gate"]
                rows.append(local.play(path, run, trials[pair], keys[pair], settings, agent))
                local.export(out / "results.csv", rows)
                write("Saved.")
        except (KeyboardInterrupt, EOFError):
            write("\nPaused. Completed games and purchases are saved. Run the same command to continue.")
        finally:
            local.export(out / "results.csv", rows)
        if len(rows) == len(runs):
            write(f"\nAll {len(runs)} games complete. Thank you!")
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant", required=True,
                        help="Pseudonymous ID such as P01 (letters, digits, - and _ only)")
    parser.add_argument("--split", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--encoding", choices=local.ENCODINGS, default="digits",
                        help="Show rows as a 0/1 table (digits) or plain sentences")
    parser.add_argument("--limit", type=int, help="Play at most N games this sitting")
    parser.add_argument("--output", type=Path, help="Override the results folder")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", args.participant):
        parser.error("--participant may only use letters, digits, - and _ (up to 32)")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    bank = local.ROOT / "generated" / args.split
    if not (bank / "runs.json").exists():
        parser.error("Generate the bank with python3 -m vat.dataset --config configs/dataset.json --output generated")
    suffix = "" if args.encoding == "digits" else f"-{args.encoding}"
    out = args.output or local.ROOT / "data" / "humans" / args.split / (args.participant + suffix)
    session(bank, out, args.participant, args.encoding, args.split, args.limit)


if __name__ == "__main__":
    main()
