"""Load Boyuan's Qwen3-4B decision activations from the full-run archives.

Each decision has a float16 array of shape (37, 2560): the embedding plus 36
residual-stream layers at the final prompt token, which predicts the action
letter. The full-run archives are under results/qwen3-4b/activations/.
"""
from __future__ import annotations

from contextlib import ExitStack
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analysis.states import ROOT, letter_decisions

RESULTS = ROOT / "results" / "qwen3-4b"
ZIP_DIR = RESULTS / "activations"


def load() -> tuple[pd.DataFrame, np.ndarray]:
    """Read one (37, 2560) activation array per decision in full.jsonl order."""
    table = letter_decisions(RESULTS / "full.jsonl", "full")
    states = np.empty((len(table), 37, 2560), dtype=np.float16)
    with ExitStack() as stack:
        archives = {}
        for i, row in enumerate(table.itertuples()):
            start = (row.line - 1) // 100 * 100 + 1
            if start not in archives:
                path = ZIP_DIR / f"full-{start:04d}-{start + 99:04d}.zip"
                archives[start] = stack.enter_context(ZipFile(path))
            with archives[start].open(f"full/{row.activation_file}") as f:
                states[i] = np.load(f, allow_pickle=False)
    return table, states
