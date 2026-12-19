"""Load the Qwen3-4B checkpoint for the letter protocol."""
from pathlib import Path


def load_qwen():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen3-4B"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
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
