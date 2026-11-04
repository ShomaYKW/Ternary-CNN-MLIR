"""Latency measurement for a compiled model callable.

Protocol: batch 1, warm-up runs (excluded), then N timed runs with perf_counter_ns.
Reports median and IQR (robust to OS-noise outliers), plus the Python call-overhead floor.
Pin the process yourself:  taskset -c 0 python benchmark/bench.py ...
"""
import gc
import time
from typing import Callable, Dict

import numpy as np


def _time_calls(fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, runs: int) -> np.ndarray:
    """Time `runs` calls of fn(x). Returns per-call latencies in nanoseconds."""
    out = np.empty(runs, dtype=np.int64)
    gc_was_enabled = gc.isenabled()
    gc.disable()                                   # no GC pauses inside the timed region
    try:
        for i in range(runs):
            t0 = time.perf_counter_ns()
            y = fn(x)
            np.asarray(y)                          # make sure the result exists before stopping the clock
            out[i] = time.perf_counter_ns() - t0
    finally:
        if gc_was_enabled:
            gc.enable()
    return out


def call_overhead_us(x: np.ndarray, runs: int = 2000) -> float:
    """Median cost of calling a do-nothing Python function with the same argument (microseconds).

    This is the floor of what Python adds to every measurement. It does NOT include the
    ctypes/memref marshalling of the real compiled call, which compile.py can measure separately.
    """
    noop = lambda a: a
    return float(np.median(_time_calls(noop, x, runs)) / 1e3)


def measure(run: Callable[[np.ndarray], np.ndarray], x: np.ndarray,
            warmup: int = 20, runs: int = 200) -> Dict[str, float]:
    """Latency statistics of run(x) in milliseconds.

    warmup: excluded calls (JIT first-touch, cache/TLB warm-up, CPU frequency ramp-up).
    runs:   timed calls; use >= 200 so the median and quartiles are stable.
    """
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"expected one image of shape [1,C,H,W], got {x.shape}")
    x = np.ascontiguousarray(x, dtype=np.float32)

    for _ in range(warmup):
        run(x)

    ns = _time_calls(run, x, runs)
    ms = ns / 1e6
    p25, p50, p75 = np.percentile(ms, [25, 50, 75])
    return {
        "median_ms": float(p50),
        "p25_ms": float(p25),
        "p75_ms": float(p75),
        "iqr_ms": float(p75 - p25),
        "min_ms": float(ms.min()),
        "max_ms": float(ms.max()),
        "mean_ms": float(ms.mean()),
        "std_ms": float(ms.std()),
        "runs": int(runs),
        "warmup": int(warmup),
        "call_overhead_us": call_overhead_us(x),
    }