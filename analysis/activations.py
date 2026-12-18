"""Load Boyuan's Qwen3-4B decision activations into one cached array.

Each decision has a float16 array of shape (37, 2560): the embedding plus 36
residual-stream layers at the final prompt token, which predicts the action
letter. The ZIPs live on branch `dev_boyuan_qwen`; copy them into
`data/activations/qwen3-4b/` (git-ignored) before running this module.
"""
from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analysis.states import ROOT, letter_decisions

ZIP_DIR = ROOT / "data" / "activations" / "qwen3-4b"
RESULTS = ROOT / "results" / "qwen3-4b"


def _archive(split: str, line: int) -> str:
    if split == "pilot":
        return "pilot.zip"
    start = (line - 1) // 100 * 100 + 1
    return f"full-{start:04d}-{start + 99:04d}.zip"


def load(split: str = "full") -> tuple[pd.DataFrame, np.ndarray]:
    """Return decision table and activations (N, 37, 2560) float16, row-aligned."""
    table = letter_decisions(RESULTS / f"{split}.jsonl", split)
    cache = ZIP_DIR / f"{split}_states.npy"
    if cache.exists():
        states = np.load(cache, mmap_mode="r")
        if len(states) == len(table):
            return table, states
    states = np.empty((len(table), 37, 2560), dtype=np.float16)
    handles: dict[str, ZipFile] = {}
    try:
        for i, row in enumerate(table.itertuples()):
            name = _archive(split, row.line)
            z = handles.setdefault(name, ZipFile(ZIP_DIR / name))
            with z.open(f"{split}/{row.activation_file}") as f:
                states[i] = np.load(f, allow_pickle=False)
    finally:
        for z in handles.values():
            z.close()
    np.save(cache, states)
    return table, states


if __name__ == "__main__":
    t, s = load("full")
    print(t.shape, s.shape, s.dtype, float(np.abs(s[:, 20]).mean()))
