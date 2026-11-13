"""L3 verification: compiled model vs the saved PyTorch reference (*_ref.npz from freeze.py).

Pass criteria (same as freeze-time F2): all outputs finite, max relative logit error < rel_tol,
at most max_flips changed predictions. Top-1 against labels is reported for both sides.
"""
import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np


def load_ref(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (inputs [N,3,32,32] f32, logits [N,10] f32, labels [N] i64)."""
    d = np.load(path)
    inputs, logits, labels = d["inputs"], d["logits"], d["labels"]
    if inputs.dtype != np.float32 or inputs.ndim != 4:
        raise ValueError(f"bad inputs in {path}: {inputs.dtype} {inputs.shape}")
    if not (len(inputs) == len(logits) == len(labels)):
        raise ValueError(f"length mismatch in {path}")
    return inputs, logits, labels


def run_all(run: Callable[[np.ndarray], np.ndarray], inputs: np.ndarray,
            progress_every: int = 2000) -> np.ndarray:
    """Run the batch-1 compiled model over every input; returns stacked logits [N, ...]."""
    outs = []
    for i in range(len(inputs)):
        outs.append(np.array(run(inputs[i:i + 1]), copy=True))   # copy: never keep a view of a reused buffer
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  [verify] {i + 1}/{len(inputs)}")
    return np.concatenate(outs)


def check(run: Callable[[np.ndarray], np.ndarray], ref_path: str, n: Optional[int] = None,
          rel_tol: float = 1e-5, max_flips: int = 1) -> Dict[str, object]:
    inputs, ref_logits, labels = load_ref(ref_path)
    n_total = len(inputs)
    if n is not None:
        inputs, ref_logits, labels = inputs[:n], ref_logits[:n], labels[:n]

    t0 = time.perf_counter()
    out = run_all(run, inputs)
    elapsed = time.perf_counter() - t0

    finite = bool(np.isfinite(out).all())
    abs_diff = np.abs(out - ref_logits)
    max_abs = float(abs_diff.max())
    rel = max_abs / float(np.abs(ref_logits).max())
    worst = int(abs_diff.max(axis=1).argmax())                   # sample index with the largest error

    pred_c, pred_r = out.argmax(1), ref_logits.argmax(1)
    flips = int((pred_c != pred_r).sum())
    passed = finite and rel < rel_tol and flips <= max_flips

    return {
        "n": int(len(inputs)),
        "n_total": int(n_total),                                 # n < n_total: verified on a subset
        "finite": finite,
        "max_abs_diff": max_abs,
        "rel_diff": rel,
        "worst_sample": worst,
        "pred_flips": flips,
        "top1_compiled": float((pred_c == labels).mean() * 100.0),
        "top1_ref": float((pred_r == labels).mean() * 100.0),
        "rel_tol": rel_tol,
        "max_flips": max_flips,
        "seconds": elapsed,
        "pass": passed,
    }