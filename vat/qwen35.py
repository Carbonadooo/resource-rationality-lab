"""Local Qwen3.5 GGUF backend for Ethan's four-switch VAT protocol."""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.request import build_opener, ProxyHandler, Request

from . import run_local as local


CONFIG = json.loads((local.ROOT / "configs/qwen35.json").read_text(encoding="utf-8"))
MODEL_PATH = local.ROOT / "models/qwen35" / CONFIG["filename"]
RUNTIME_DIR = local.ROOT / ".runtime" / ("llama-" + CONFIG["runtime"])
BINARY = "llama-server.exe" if os.name == "nt" else "llama-server"
MODEL_REFERENCE = RUNTIME_DIR.parent / "qwen35-model-path.txt"


def default_model():
    """A verified external model may be reused across local checkouts."""
    if not MODEL_PATH.is_file() and MODEL_REFERENCE.is_file():
        path = Path(MODEL_REFERENCE.read_text(encoding="utf-8").strip())
        if path.is_absolute() and path.is_file():
            return path
    return MODEL_PATH


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def executable(path=None):
    if path:
        return Path(path).resolve()
    default = RUNTIME_DIR / BINARY
    return default if default.is_file() else Path(shutil.which(BINARY) or default)


def options(budget=None, seed=None):
    if CONFIG["enable_thinking"] is not False:
        raise ValueError("The free-response protocol requires enable_thinking=false")
    cap = CONFIG["max_tokens"] if budget is None else budget
    if cap < 1:
        raise ValueError("Output budget must be positive")
    result = dict(CONFIG["sampling"], num_predict=cap, num_ctx=cap + CONFIG["context_reserve"])
    if seed is not None:
        result["seed"] = seed
    if not 0 <= result["seed"] < 2**32 - 1:
        raise ValueError("Seed must be in [0, 4294967294]")
    return result


def decision(run, evidence, encoding="digits"):
    prompt, choices = local.decision(run, evidence, encoding)
    # Only the response instructions differ. The original request used a JSON grammar.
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


def interpret(reply, choices, elapsed):
    usage = reply.get("usage") or {}
    item = (reply.get("choices") or [{}])[0]
    msg = item.get("message") or {}
    thinking = msg.get("reasoning_content") or msg.get("reasoning") or ""
    reason = item.get("finish_reason")
    trace = dict(timestamp=datetime.now(timezone.utc).isoformat(), done_reason=reason,
                 content=msg.get("content"), thinking=thinking, total_duration=elapsed,
                 prompt_tokens=usage.get("prompt_tokens"), generated_tokens=usage.get("completion_tokens"),
                 thinking_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                 if thinking else 0, choices=choices, response=reply)
    if reason != "stop":
        raise local.Incomplete(f"Incomplete generation: {reason}", trace)
    try:
        action, explanation = parse_final(trace["content"], choices)
    except ValueError as exc:
        raise local.Incomplete(f"Malformed or illegal action: {exc}", trace) from exc
    if not isinstance(trace["generated_tokens"], int):
        raise local.Incomplete("Missing completion token count", trace)
    trace.update(explanation=explanation, action=action)
    return dict(action=action, forced=False, duration_ns=elapsed, trace=trace,
                **{k: trace[k] for k in ("timestamp", "prompt_tokens", "generated_tokens", "thinking_tokens")})


def post(opener, url, prompt, choices, settings):
    data = json.dumps(payload(prompt, settings)).encode()
    req = Request(url + "/v1/chat/completions", data, {"Content-Type": "application/json"})
    before = time.monotonic_ns()
    try:
        with opener.open(req, timeout=local.TIMEOUT) as res:
            reply = json.load(res)
    except (OSError, HTTPException, ValueError) as exc:
        raise local.Incomplete(f"Local inference failed: {exc}", dict(choices=choices, error=str(exc))) from exc
    return interpret(reply, choices, time.monotonic_ns() - before)


@contextmanager
def server(binary, model, out, context, layers, parallel=1):
    """Serve the local GGUF only on loopback, with a separate context per slot."""
    if not model.is_file() or digest(model) != CONFIG["sha256"]:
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
