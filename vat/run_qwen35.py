"""Run or export matched VAT questions with free-form Qwen3.5-9B explanations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import time
from urllib.request import build_opener, ProxyHandler, Request

from . import dataset, run_local as local, run_reasoning, setup_qwen35 as setup


ANALYSIS = r'''root ::= "Evidence analysis:" block "\n\nPoint values:" block "\n\nDecision rationale: " line "\n" action
block ::= (" " | "\n") line ("\n" line)*
line ::= [^\n\r]+'''


def action_rule(choices):
    # GBNF literals contain the JSON text, including the quoted action value.
    actions = [json.dumps(json.dumps({"action": a}, separators=(",", ":"))) for a in choices]
    return "\naction ::= " + " | ".join(actions) + "\n"


def options(budget=16384, seed=42):
    if budget < 1 or not 0 <= seed < 2**32 - 1:
        raise ValueError("Expected positive token budget and seed in [0, 4294967294]")
    return dict(seed=seed, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                presence_penalty=1.5, repeat_penalty=1.0, num_predict=budget, num_ctx=budget + 2048)


def decision(run, evidence, encoding="digits"):
    prompt, choices = local.decision(run, evidence, encoding)
    original = 'Reply with a JSON object with one key "action".'
    if prompt.count(original) != 1:
        raise ValueError("Unexpected response instructions in the shared prompt")
    prompt = prompt.replace(
        original, 'Explain your decision using the visible evidence and point values. '
        'On the last line, write only a JSON object with one key "action".')
    return prompt + "\nLegal values for action: " + ", ".join(choices) + ".", choices


def parse_final(content, choices):
    """Read only a final JSON action. A previous example or reasoning never selects a move."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Missing final action")
    lines = content.strip().splitlines()
    if lines[-1].strip() == "```":
        start = next((i for i in range(len(lines) - 2, -1, -1)
                      if lines[i].strip().startswith("```")), None)
        if start is None or lines[start].strip().lower() not in ("```", "```json"):
            raise ValueError("Malformed final JSON fence")
        raw = "\n".join(lines[start + 1:-1]).strip()
    else:
        # Permit an indented final object, but never look past trailing prose.
        start = next((i for i in range(len(lines) - 1, -1, -1)
                      if lines[i].lstrip().startswith("{")), len(lines))
        raw = "\n".join(lines[start:]).strip()
    if not raw.startswith("{"):
        raise ValueError("Expected final JSON action on its own line")
    pairs = json.loads(raw, object_pairs_hook=list)
    if len(pairs) != 1 or pairs[0][0] != "action" or pairs[0][1] not in choices:
        raise ValueError("Expected exactly one legal action")
    return pairs[0][1], "\n".join(lines[:start]).strip()


def payload(prompt, settings):
    params = dict(settings["options"])
    params.pop("num_ctx")
    return dict(messages=[dict(role="user", content=prompt)], stream=False,
                chat_template_kwargs=dict(enable_thinking=False),
                max_tokens=params.pop("num_predict"), **params)


def interpret(reply, choices, elapsed, continuation=None):
    usage = reply.get("usage") or {}
    item = (reply.get("choices") or [{}])[0]
    msg = item.get("message") or {}
    reason = item.get("finish_reason")
    trace = dict(timestamp=datetime.now(timezone.utc).isoformat(), done_reason=reason,
                 content=msg.get("content"), thinking="", total_duration=elapsed,
                 prompt_tokens=usage.get("prompt_tokens"), generated_tokens=usage.get("completion_tokens"),
                 thinking_tokens=0, choices=choices, response=reply)
    if msg.get("reasoning_content") or msg.get("reasoning"):
        raise local.Incomplete("Unexpected thinking output", trace)
    if continuation is not None:
        # Preserve both raw replies, including any unfinished explanation.
        trace["continuation"] = continuation
        tail = (continuation.get("choices") or [{}])[0]
        extra = (continuation.get("usage") or {}).get("completion_tokens")
        if (reason != "length" or tail.get("finish_reason") != "stop"
                or not isinstance(tail.get("text"), str) or not isinstance(extra, int)
                or not isinstance(trace["generated_tokens"], int) or not isinstance(trace["content"], str)):
            raise local.Incomplete("Incomplete action continuation", trace)
        trace["content"] += tail["text"]
        trace["generated_tokens"] += extra
        trace["done_reason"] = "length+stop"
    elif reason != "stop":
        raise local.Incomplete(f"Incomplete generation: {reason}", trace)
    try:
        action, explanation = parse_final(trace["content"], choices)
    except ValueError as exc:
        raise local.Incomplete(f"Malformed or illegal action: {exc}", trace) from exc
    if not isinstance(trace["generated_tokens"], int):
        raise local.Incomplete("Missing completion token count", trace)
    trace.update(explanation=explanation, action=action)
    return dict(action=action, forced=continuation is not None, duration_ns=elapsed, trace=trace,
                **{k: trace[k] for k in ("timestamp", "prompt_tokens", "generated_tokens", "thinking_tokens")})


def post(opener, url, prompt, choices, settings):
    def request(path, body):
        req = Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with opener.open(req, timeout=local.TIMEOUT) as res:
            return json.load(res)

    data = payload(prompt, settings)
    if settings.get("grammar"):
        data["grammar"] = settings["grammar"] + action_rule(choices)
    before = time.monotonic_ns()
    reply = continuation = None
    try:
        reply = request("/v1/chat/completions", data)
        item = (reply.get("choices") or [{}])[0]
        msg = item.get("message") or {}
        if (settings.get("action_reserve") and item.get("finish_reason") == "length"
                and msg.get("content") and not (msg.get("reasoning_content") or msg.get("reasoning"))):
            # Resume the same assistant text. Only the model selects the legal action.
            chat = {k: data.pop(k) for k in ("messages", "chat_template_kwargs")}
            prefix = request("/apply-template", chat)["prompt"]
            data.update(prompt=prefix + msg["content"], max_tokens=settings["action_reserve"],
                        grammar='root ::= "\\n\\n" action' + action_rule(choices))
            continuation = request("/v1/completions", data)
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        trace = dict(choices=choices, error=str(exc), response=reply)
        raise local.Incomplete(f"Local inference failed: {exc}", trace) from exc
    return interpret(reply, choices, time.monotonic_ns() - before, continuation)


@contextmanager
def server(binary, model, out, context, layers, parallel=1):
    """Serve the local GGUF only on loopback, with a separate context per slot."""
    if not model.is_file() or setup.digest(model) != setup.MODEL_SHA256:
        raise ValueError("Missing or incorrect GGUF. Run python -m vat.setup_qwen35 or check --model.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [str(binary), "-m", str(model.resolve()), "--offline", "--host", "127.0.0.1",
            "--port", str(port), "--no-ui", "--no-slots", "--no-mmproj", "-ngl", layers,
            "-np", str(parallel), "-c", str(context * parallel), "--no-context-shift", "-fa", "on",
            "--jinja", "--reasoning", "off", "--reasoning-format", "deepseek"]
    opener = build_opener(ProxyHandler({}))
    log = out / "server.log"
    with log.open("a", encoding="utf-8") as stream:
        proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited. See {log}")
                try:
                    with opener.open(url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except (OSError, HTTPException):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"llama-server startup timed out. See {log}")
            yield lambda prompt, choices, settings: post(build_opener(ProxyHandler({})), url, prompt, choices, settings)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def cases(files, condition, encoding="digits"):
    controls = list(run_reasoning.cases(files, False, encoding))
    for _, trial, key in controls:
        gate = trial["gate"]
        rows = list(zip(trial["experiment"], key["outputs"]))
        possible = {dataset.answer(gate, h) for h in dataset.hs(gate)
                    if all(dataset.circuit(gate, h, x) == y for x, y in rows)}
        if possible != {tuple(key["answer"])}:
            raise ValueError(f"Invalid scoring key for {trial['experiment_id']} / {gate}")
    if condition == "all16":
        return controls
    by_pair = {(t["experiment_id"], t["gate"]): (t, k) for _, t, k in controls}
    runs = json.loads(files["runs"])["runs"]
    for run in runs:
        start, cap = run["initial_observations"], run["max_purchases"]
        if start < 0 or cap < 0 or start + cap > 16:
            raise ValueError("Invalid reveal limit")
    ids = {run["run_id"] for run in runs}
    if len(ids) != len(runs) or not all(re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", uid) for uid in ids):
        raise ValueError("Unsafe or duplicate run ID")
    return [(local.encoded(run, encoding), *by_pair[run["experiment_id"], run["gate"]]) for run in runs]


def balanced_full100(puzzles):
    """Assign one condition per ordering using only public IDs and conditions."""
    ids = [f"full-{i:03d}" for i in range(100)]
    cells = [(gate, cost, frame) for gate in ("and", "and_or") for cost, frame in
             [(0, "neutral"), (2, "gain"), (2, "loss"), (10, "gain"), (10, "loss")]] * 10
    random.Random(42).shuffle(cells)
    assignment = dict(zip(ids, cells))
    selected = []
    for run, trial, key in puzzles:
        if assignment.get(run["experiment_id"]) == (run["gate"], run["cost"], run["framing"]):
            selected.append((run, trial, key))
    selected.sort(key=lambda case: case[0]["experiment_id"])
    if [r["experiment_id"] for r, _, _ in selected] != ids:
        raise ValueError("Expected exactly one assigned condition per full-bank ordering")
    return selected


def select(puzzles, args):
    filters = ("run_id", "experiment_id", "gate", "cost", "framing")
    matches = [p for p in puzzles if all(getattr(args, k) is None or p[0][k] == getattr(args, k)
                                         for k in filters)]
    if not matches:
        raise ValueError("No matching questions. Check split, condition, encoding and filters.")
    return matches[:args.limit]


def opening(case, encoding):
    """A shareable question with no key, private difficulty fields or future rows."""
    run, trial, key = case
    n = run["initial_observations"]
    visible = list(zip(trial["experiment"][:n], key["outputs"][:n]))
    prompt, choices = decision(run, visible, encoding)
    return dict(run_id=run["run_id"], experiment_id=run["experiment_id"], gate=run["gate"],
                cost=run["cost"], framing=run["framing"], encoding=encoding,
                prompt=prompt, choices=choices)


def settings_for(args, files, binary):
    if not binary.is_file():
        raise ValueError("Run python -m vat.setup_qwen35 first or pass --server.")
    settings = dict(model=setup.MODEL, revision=setup.REVISION, digest=setup.MODEL_SHA256,
                    server_sha256=setup.digest(binary), gpu=local.gpu(), gpu_layers=args.gpu_layers,
                    split=args.split, condition=args.condition, encoding=args.encoding,
                    think=False, force_answer=False, parallel=args.parallel,
                    options=options(args.budget, args.seed),
                    bank_sha256={k: sha256(v).hexdigest() for k, v in files.items()},
                    source_sha256={Path(f).name: setup.digest(Path(f))
                                   for f in (__file__, local.__file__, run_reasoning.__file__)})
    if args.full100:
        settings["options"]["num_ctx"] = 9216
        settings.update(format="analysis", grammar=ANALYSIS, action_reserve=32, selection_seed=42,
                        selection="one assignment per ordering, equal cell sizes")
    return settings


def batch(args, files, puzzles, chosen):
    mode = "all16" if args.condition == "all16" else "direct"
    if args.encoding == "sentences":
        mode += "-sentences"
    if args.full100:
        mode = "analysis100"
    out = args.output or local.ROOT / "data/qwen35-9b" / args.split / mode
    records = out / "runs"
    records.mkdir(parents=True, exist_ok=True)
    binary = args.server.resolve() if args.server else setup.RUNTIME_DIR / setup.BINARY
    settings = settings_for(args, files, binary)
    with (out / ".lock").open("a") as lock:
        local.lock_batch(lock)
        meta = out / "settings.json"
        if meta.exists() and json.loads(meta.read_bytes()) != settings:
            raise ValueError("Settings, source or bank changed. Choose a fresh --output directory.")
        local.save(meta, settings)
        done = {}
        for run, _, _ in puzzles:
            path = records / (run["run_id"] + ".json")
            if path.exists():
                checkpoint = json.loads(path.read_bytes())
                if checkpoint["run"] != run:
                    raise ValueError("Mismatched checkpoint")
                if "result" in checkpoint:
                    done[run["run_id"]] = checkpoint["result"]

        def export():
            local.export(out / "results.csv", [done[r["run_id"]] for r, _, _ in puzzles if r["run_id"] in done])

        pending = [p for p in chosen if p[0]["run_id"] not in done]
        print(f"{len(pending)} pending of {len(chosen)} selected. Saving to {out}", flush=True)
        export()
        if not pending:
            return

        def play(case):
            run, trial, key = case
            return local.play(records / (run["run_id"] + ".json"), run, trial, key, settings,
                              decide=decision, agent=predict)

        failures = 0
        with server(binary, args.model, out, settings["options"]["num_ctx"], args.gpu_layers, args.parallel) as predict:
            pool = ThreadPoolExecutor(args.parallel)
            try:
                tasks = {pool.submit(play, p): p[0]["run_id"] for p in pending}
                for future in as_completed(tasks):
                    uid = tasks[future]
                    try:
                        row = done[uid] = future.result()
                    except local.Incomplete as exc:
                        failures += 1
                        with (out / "failures.jsonl").open("a", encoding="utf-8") as stream:
                            print(json.dumps(dict(run_id=uid, error=str(exc))), file=stream)
                        print(f"Unscored {uid}: {exc}", flush=True)
                        continue
                    print(row["experiment_id"], row["gate"], row["framing"], row["cost"],
                          "purchases", row["purchases"], "correct", row["correct"], flush=True)
                    if len(done) % 10 == 0:
                        export()
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
                export()
        if failures:
            raise SystemExit(f"{failures} unscored. See failures.jsonl. Rerun to retry incomplete games.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", type=Path, default=local.ROOT / "generated", help="Parent of pilot/ and full/")
    ap.add_argument("--full100", action="store_true", help="Replay the balanced 100-game analysis configuration")
    ap.add_argument("--split", choices=("pilot", "full"))
    ap.add_argument("--condition", choices=("sequential", "all16"), default="sequential")
    ap.add_argument("--encoding", choices=local.ENCODINGS, default="digits")
    ap.add_argument("--experiment-id")
    ap.add_argument("--run-id")
    ap.add_argument("--gate", choices=("and", "and_or"))
    ap.add_argument("--framing", choices=("gain", "loss", "neutral"))
    ap.add_argument("--cost", type=float)
    ap.add_argument("--limit", type=int, help="First N matching conditions in bank order")
    ap.add_argument("--export-prompts", type=Path, help="Only export visible opening prompts to JSONL")
    ap.add_argument("--validate-only", action="store_true", help="Check inputs without a model")
    ap.add_argument("--model", type=Path, default=setup.default_model())
    ap.add_argument("--server", type=Path)
    ap.add_argument("--gpu-layers", default="auto", help="auto, all, or e.g. 0 for CPU")
    ap.add_argument("--parallel", type=int, choices=range(1, 7), help="Default 6 with --full100, otherwise 1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, help="Max tokens per decision, 8192 with --full100, otherwise 16384")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.full100 and (args.split == "pilot" or args.condition != "sequential" or args.encoding != "digits"
                         or args.seed != 42 or args.budget not in (None, 8192)):
        ap.error("--full100 requires full, sequential, digits, seed 42 and budget 8192")
    args.split = args.split or ("full" if args.full100 else "pilot")
    args.parallel = args.parallel or (6 if args.full100 else 1)
    if args.budget is None:
        args.budget = 8192 if args.full100 else 16384
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    if args.gpu_layers not in ("auto", "all") and not args.gpu_layers.isdecimal():
        ap.error("--gpu-layers expects auto, all or a nonnegative integer")
    try:
        options(args.budget, args.seed)
        files = {k: (args.bank / args.split / f"{k}.json").read_bytes() for k in ("manifest", "answer_key", "runs")}
        puzzles = cases(files, args.condition, args.encoding)
        total = len(puzzles)
        if args.full100:
            puzzles = balanced_full100(puzzles)
        chosen = select(puzzles, args)
        print(f"{len(chosen)}/{total} questions selected ({args.split}, {args.condition})", flush=True)
        if args.export_prompts:
            args.export_prompts.parent.mkdir(exist_ok=True, parents=True)
            with args.export_prompts.open("x", encoding="utf-8", newline="\n") as stream:
                for case in chosen:
                    print(json.dumps(opening(case, args.encoding)), file=stream)
            return
        if not args.validate_only:
            batch(args, files, puzzles, chosen)
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
