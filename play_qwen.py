"""Play one local VAT game with Qwen3-4B. Start python -m vat first."""
import argparse
import json
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post(path, payload):
    request = Request("http://127.0.0.1:8766" + path,
                      data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(error.read().decode()) from error


def play(config, reply, metadata):
    state = post("/api/new", config)
    task_id = state["id"]
    directory = Path("model_logs")
    directory.mkdir(exist_ok=True)
    with (directory / f"{task_id}.jsonl").open("x", encoding="utf-8") as log:
        def record(event):
            print(json.dumps(event, ensure_ascii=False), file=log, flush=True)

        record({"task_id": task_id, "config": state["config"], **metadata})
        while state["status"] == "active":
            prompt = state["model_prompt"]
            started = monotonic()
            response = reply(prompt)
            if isinstance(response, str):
                response = {"reply": response}
            record({"visible_rows": state["revealed"], "prompt": prompt,
                    "seconds": round(monotonic() - started, 3), **response})
            try:
                answer = response["reply"]
                if metadata.get("enable_thinking"):
                    _, separator, answer = answer.rpartition("</think>")
                    if not separator:
                        raise ValueError("Thinking did not finish within the token limit.")
                lines = answer.strip().splitlines()
                if len(lines) >= 3 and lines[0].lower() in {"```json", "```"} and lines[-1] == "```":
                    answer = "\n".join(lines[1:-1])
                move = json.loads(answer)
                state = post("/api/action", {"id": task_id, "move": move})
                print(f"{state['revealed']} rows visible, action {move['action']}", flush=True)
            except (ValueError, RuntimeError) as error:
                record({"error": str(error)})
                raise SystemExit(f"Invalid move in {task_id}. See {log.name}.") from error
        record({"result": state["result"]})
        if "save_warning" in state:
            raise RuntimeError(state["save_warning"])
    print(f"Game log: logs/{task_id}.json")
    print(f"Net reward: {state['result']['net_reward']}")


def finish_at_limit(model, tokenizer, inputs, generated):
    """Close a full thinking budget and let Qwen generate its own final action."""
    import torch

    boundary = tokenizer.encode("\n</think>\n\n", add_special_tokens=False)
    prefix = inputs.input_ids[0].tolist() + generated + boundary
    tokens = torch.tensor([prefix], device=inputs.input_ids.device)
    output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                            prefill_chunk_size=256, max_new_tokens=96, do_sample=False)
    final = output[0, len(prefix):].tolist()
    return {
        "reply": tokenizer.decode(generated + boundary + final, skip_special_tokens=True).strip(),
        "thinking_tokens": len(generated) - int(generated[0] == tokenizer.convert_tokens_to_ids("<think>")),
        "generated_tokens": len(generated) + len(final),
        "forced_thinking_end": True,
    }


def load_qwen():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen3-4B"
    # Apple silicon (MPS) runs BF16 too; CPU float32 needs ~16 GB and is impractical.
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        dtype = torch.float16  # e.g. T4: no native bfloat16
    else:
        dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    print(f"Loading {model_id} on {device}", flush=True)
    local_dir = Path(__file__).resolve().parent / "models" / "Qwen3-4B"
    source = local_dir if local_dir.is_dir() else model_id
    revision = "1cfa9a7208912126459214e8b04321603b3df60c"
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, revision=revision).to(device).eval()
    if source == local_dir:
        marker = local_dir / "revision.txt"
        revision = marker.read_text(encoding="ascii").strip() if marker.is_file() else "local-unverified"
        tokenizer = AutoTokenizer.from_pretrained(local_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)

    return model, tokenizer, model_id, revision


def main():
    import torch
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default="pilot-001", help="VAT task seed")
    parser.add_argument("--cost", type=float, default=2)
    parser.add_argument("--wording", choices=["neutral", "investment"], default="neutral")
    parser.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking before each move")
    args = parser.parse_args()
    max_tokens = 4096 if args.thinking else 96

    model, tokenizer, model_id, revision = load_qwen()
    device, dtype = model.device.type, model.dtype

    @torch.inference_mode()
    def reply(prompt):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=args.thinking,
        )
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
        output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        generated = output[0, inputs.input_ids.shape[1]:].tolist()
        answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
        response = {"reply": answer, "generated_tokens": len(generated)}
        if args.thinking:
            end = tokenizer.convert_tokens_to_ids("</think>")
            if end not in generated and len(generated) == max_tokens:
                return finish_at_limit(model, tokenizer, inputs, generated)
            if end in generated:
                start = int(generated[0] == tokenizer.convert_tokens_to_ids("<think>"))
                response["thinking_tokens"] = generated.index(end) - start
        return response

    config = {"participant": model_id, "seed": args.seed, "cost": args.cost, "wording": args.wording}
    play(config, reply, {
        "model": model_id, "revision": revision, "device": device, "dtype": str(dtype),
        "transformers": transformers.__version__, "torch": str(torch.__version__),
        "enable_thinking": args.thinking, "do_sample": False, "max_new_tokens": max_tokens,
        "extra_answer_tokens_at_limit": 96 if args.thinking else 0,
    })


if __name__ == "__main__":
    main()
