"""Thinking-mode letter task with activations along the reasoning trace.

Same games, prompts and letter readout as `run_sequencing.py` (Boyuan's
protocol), so each decision pairs with his direct-mode record by run ID and
purchase count. Differences, all recorded in `settings`:

- Thinking is sampled with Qwen3's recommended thinking sampler (temperature
  0.6, top-p 0.95, top-k 20) because greedy decoding loops in thinking mode.
  The seed depends only on run ID and purchase count.
- After generation, one teacher-forced pass over prompt + reasoning + "Answer:"
  reads the letter logits and stores hidden states: all 37 layers at the
  decision token, and every 6th layer at every `--stride`th reasoning token.
  A trace that reaches the budget is closed with </think> (budget forcing),
  flagged as `forced_thinking_end`.

Outputs per game: `<run_id>.json` and one `<run_id>-<k>.npz` per decision with
`decision` (37, 2560), `trace` (positions, 10, 2560) and `positions`.
"""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from play_qwen import load_qwen
from run_sequencing import decision, load_tasks, read_json, relevant_inputs, score

TRACE_LAYERS = list(range(0, 37, 6))  # embedding, 6, 12, ..., 36 (keeps files ~7 MB per decision)


def think_and_read(model, tokenizer, prompt, choices, budget, seed, stride):
    import torch

    enc = lambda text: tokenizer.encode(text, add_special_tokens=False)
    prefix = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True)
    tokens = enc(prefix) + enc("<think>\n")
    start = len(tokens)
    end = tokenizer.convert_tokens_to_ids("</think>")
    torch.manual_seed(seed)
    ids = torch.tensor([tokens], device=model.device)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=budget,
                         do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                         eos_token_id=[end, tokenizer.eos_token_id])
    trace = out[0, start:].tolist()
    forced = True
    if trace and trace[-1] == end:
        trace.pop()
        forced = False
    elif trace and trace[-1] == tokenizer.eos_token_id:
        trace.pop()  # ended the reply inside thinking: treat like a forced close
    tokens = tokens + trace + [end] + enc("\n\n") + enc("Answer:")
    labels = list(choices)
    label_ids = [enc(k)[0] for k in labels]
    full = torch.tensor([tokens], device=model.device)
    res = model(input_ids=full, output_hidden_states=True, use_cache=False, logits_to_keep=1)
    logits = res.logits[0, -1, label_ids].float()
    probs = logits.softmax(-1).tolist()
    selected = labels[int(logits.argmax())]
    hs = res.hidden_states
    decision_states = torch.stack([h[0, -1] for h in hs]).half().cpu().numpy()
    positions = list(range(start, start + len(trace), stride))
    if trace and positions[-1] != start + len(trace) - 1:
        positions.append(start + len(trace) - 1)
    if positions:
        pos = torch.tensor(positions, device=model.device)
        trace_states = torch.stack([hs[l][0, pos] for l in TRACE_LAYERS], 1).half().cpu().numpy()
    else:
        trace_states = np.zeros((0, len(TRACE_LAYERS), decision_states.shape[1]), np.float16)
    del res, hs
    return {
        "decision_token": selected, "action": choices[selected], "options": choices,
        "thinking_text": tokenizer.decode(trace), "thinking_tokens": len(trace),
        "forced_thinking_end": forced,
        "action_logits": dict(zip(labels, logits.tolist())),
        "action_probabilities": dict(zip(labels, probs)),
        "decision_prefix": "Answer:", "context_tokens": len(tokens),
    }, decision_states, trace_states, [p - start for p in positions]


def play(task, rows, output, infer, settings):
    key = task["run_id"]
    target = output / f"{key}.json"
    if target.exists() and "correct" in read_json(target):
        print("Already complete", key, flush=True)
        return
    started, steps = monotonic(), []
    for bought in range(task["max_purchases"] + 1):
        visible = rows[:task["initial_observations"] + bought]
        prompt, options = decision(task, visible, bought)
        seed = int(sha256(f"{key}:{bought}".encode()).hexdigest()[:8], 16)
        t0 = monotonic()
        result, dec, trace, pos = infer(prompt, options, seed)
        name = f"{key}-{bought}.npz"
        np.savez(output / name, decision=dec, trace=trace, positions=np.array(pos, np.int32))
        steps.append({"prompt": prompt, "bought": bought, "seed": seed, "activation_file": name,
                      "seconds": round(monotonic() - t0, 2), **result})
        print(key[:8], task["gate"], task["framing"], task["cost"], "bought", bought,
              result["action"], f"{result['thinking_tokens']} tok", "forced" * result["forced_thinking_end"],
              f"{steps[-1]['seconds']}s", flush=True)
        if result["action"]["action"] == "guess":
            break
    correct = steps[-1]["action"]["variables"] == relevant_inputs(rows)
    record = {"task": task, "settings": settings, "decisions": steps, "purchases": bought,
              "guess": steps[-1]["action"]["variables"], "correct": correct,
              "net_reward": score(task, bought, correct), "seconds": round(monotonic() - started, 2)}
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    tmp.replace(target)
    print("Complete", key[:8], "correct" if correct else "wrong", record["seconds"], "s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--shard", default="0/1", help="i/n: play every nth game starting at i (parallel workers)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--order", choices=["bank", "interleave"], default="interleave",
                    help="interleave cycles conditions so a partial run still covers all of them")
    args = ap.parse_args()
    tasks = list(load_tasks(args.manifest, args.manifest.with_name("runs.json")))
    if args.order == "interleave":
        by_exp = {}
        for t in tasks:
            by_exp.setdefault(t[0]["experiment_id"], []).append(t)
        tasks = [t for group in zip(*by_exp.values()) for t in group]
    i, n = map(int, args.shard.split("/"))
    tasks = tasks[:args.limit][i::n]
    args.output.mkdir(parents=True, exist_ok=True)
    import torch
    import transformers
    model, tokenizer, model_id, revision = load_qwen()
    settings = {"model": model_id, "revision": revision, "torch": str(torch.__version__),
                "transformers": transformers.__version__, "device": model.device.type,
                "dtype": str(model.dtype), "thinking_budget": args.budget, "sampler":
                {"temperature": 0.6, "top_p": 0.95, "top_k": 20}, "trace_layers": TRACE_LAYERS,
                "trace_stride": args.stride, "protocol": "sequencing-letter-v1+trace"}
    with torch.inference_mode():
        for task, rows in tasks:
            play(task, rows, args.output,
                 lambda p, c, s: think_and_read(model, tokenizer, p, c, args.budget, s, args.stride),
                 settings)


if __name__ == "__main__":
    main()
