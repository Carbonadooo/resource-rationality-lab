"""Apple-silicon backend for the thinking trace run (MLX, same BF16 weights).

PyTorch generation on MPS ran at ~2 tokens/s here; MLX runs ~10 tokens/s with
the identical pinned Qwen3-4B checkpoint. Protocol, outputs and seeds match
`run_thinking_trace.py`; only the backend differs. Hidden states follow the
Transformers convention: index 0 is the embedding output, 1..35 are block
outputs, and 36 is the final block output after the final RMSNorm.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from analysis.run_thinking_trace import TRACE_LAYERS, play
from run_sequencing import load_tasks

MODEL_ID, REVISION = "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"


def hidden_states(model, tokens):
    """Teacher-forced pass returning a list of 37 (T, d) arrays and final logits."""
    from mlx_lm.models.base import create_attention_mask

    inner = model.model
    h = inner.embed_tokens(mx.array([tokens]))
    states = [h[0]]
    mask = create_attention_mask(h, None)
    for i, layer in enumerate(inner.layers):
        h = layer(h, mask, None)
        states.append(h[0] if i < len(inner.layers) - 1 else inner.norm(h)[0])
    last = states[-1][-1:]
    logits = (inner.embed_tokens.as_linear(last) if model.args.tie_word_embeddings
              else model.lm_head(last))
    return states, logits[0]


def make_infer(model, tokenizer, budget, stride):
    enc = lambda text: tokenizer.encode(text, add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("</think>")
    eos = tokenizer.eos_token_id
    sampler = make_sampler(temp=0.6, top_p=0.95, top_k=20)

    def infer(prompt, choices, seed):
        prefix = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=True)
        tokens = enc(prefix) + enc("<think>\n")
        start = len(tokens)
        mx.random.seed(seed)
        trace, forced = [], True
        for resp in stream_generate(model, tokenizer, mx.array(tokens), max_tokens=budget, sampler=sampler):
            if resp.token == end:
                forced = False
                break
            if resp.token == eos:
                break
            trace.append(resp.token)
        tokens = tokens + trace + [end] + enc("\n\n") + enc("Answer:")
        labels = list(choices)
        label_ids = [enc(k)[0] for k in labels]
        states, logits = hidden_states(model, tokens)
        letter = np.array(logits[mx.array(label_ids)].astype(mx.float32))
        probs = np.exp(letter - letter.max())
        probs /= probs.sum()
        selected = labels[int(letter.argmax())]
        decision_states = np.stack([np.array(s[-1].astype(mx.float16)) for s in states])
        positions = list(range(start, start + len(trace), stride))
        if trace and positions[-1] != start + len(trace) - 1:
            positions.append(start + len(trace) - 1)
        if positions:
            pos = mx.array(positions)
            trace_states = np.stack([np.array(states[l][pos].astype(mx.float16)) for l in TRACE_LAYERS], 1)
        else:
            trace_states = np.zeros((0, len(TRACE_LAYERS), decision_states.shape[1]), np.float16)
        return {
            "decision_token": selected, "action": choices[selected], "options": choices,
            "thinking_text": tokenizer.decode(trace), "thinking_tokens": len(trace),
            "forced_thinking_end": forced,
            "action_logits": dict(zip(labels, letter.tolist())),
            "action_probabilities": dict(zip(labels, probs.tolist())),
            "decision_prefix": "Answer:", "context_tokens": len(tokens),
        }, decision_states, trace_states, [p - start for p in positions]

    return infer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    tasks = list(load_tasks(args.manifest, args.manifest.with_name("runs.json")))
    by_exp = {}
    for t in tasks:  # interleave so a partial run covers every condition
        by_exp.setdefault(t[0]["experiment_id"], []).append(t)
    tasks = [t for group in zip(*by_exp.values()) for t in group]
    args.output.mkdir(parents=True, exist_ok=True)
    import mlx_lm
    model, tokenizer = load(snapshot_download(MODEL_ID, revision=REVISION))
    settings = {"model": MODEL_ID, "revision": REVISION, "backend": "mlx", "mlx_lm": mlx_lm.__version__,
                "dtype": "bfloat16", "thinking_budget": args.budget,
                "sampler": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                "trace_layers": TRACE_LAYERS, "trace_stride": args.stride,
                "protocol": "sequencing-letter-v1+trace"}
    infer = make_infer(model, tokenizer, args.budget, args.stride)
    for task, rows in tasks[:args.limit]:
        play(task, rows, args.output, infer, settings)


if __name__ == "__main__":
    main()
