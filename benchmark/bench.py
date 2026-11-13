"""Benchmark one compiled model variant end to end.

  compile (fixed PIPELINE) -> L3 verify vs ref.npz -> latency (end-to-end and kernel-only)
  -> results/<model>/<tag>.json (environment record, file hashes, and the IR's manifest entry
     from compiler/ir/<model>/manifest.json, i.e. the exact ternary-opt command that made it)

Usage (pin to one core; benchmark/run_all.sh runs the whole grid):
  taskset -c 0 python benchmark/bench.py --model resnet8 --tag B0_resnet8 \
      --mlir compiler/ir/resnet8/FP32/fp32.linalg-on-tensors.mlir \
      --ref runs/resnet8_fp32/resnet8_fp32_ref.npz
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compile import PIPELINE, CompiledModel  # noqa: E402
import env  # noqa: E402
import timing  # noqa: E402
import verify  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
MODELS = ["resnet8", "mobilenetv3", "resnet18"]          # = results/ and compiler/ir/ subfolders


def sha256(path: str) -> str:
    """Content hash: proves which exact .mlir / ref file produced a result."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def provenance(model: str, mlir: str, digest: str):
    """Manifest entry (compiler/gen_variants.py) for this IR file, or None with a warning."""
    manifest = REPO / "compiler" / "ir" / model / "manifest.json"
    try:
        key = str(Path(mlir).resolve().relative_to(REPO))
        entry = json.loads(manifest.read_text()).get(key)
    except (OSError, ValueError):
        entry = None
    if entry is None:
        print(f"[warn] {mlir} has no entry in {manifest.relative_to(REPO)}; run compiler/gen_variants.py")
        return None
    if not entry["sha256"].startswith(digest):
        print(f"[warn] {mlir} changed since its manifest entry (sha {digest} vs {entry['sha256'][:16]})")
        return {**entry, "stale": True}
    return entry


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=MODELS, help="result subfolder and IR manifest")
    p.add_argument("--tag", required=True, help="result name, e.g. B0_resnet8, B1_resnet8, A_resnet8")
    p.add_argument("--mlir", required=True, help="linalg-on-tensors .mlir (stock export or pass output)")
    p.add_argument("--ref", required=True, help="*_ref.npz (full) or *_ref1k.npz (quick)")
    p.add_argument("--n-verify", type=int, default=None, help="verify on the first N samples (default: all)")
    p.add_argument("--rel-tol", type=float, default=1e-5)
    p.add_argument("--max-flips", type=int, default=1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--opt-level", type=int, default=3)
    p.add_argument("--force", action="store_true", help="time even if verification fails (marked invalid)")
    a = p.parse_args()

    # 1. compile
    t0 = time.perf_counter()
    model = CompiledModel(a.mlir, opt_level=a.opt_level)
    compile_s = time.perf_counter() - t0
    print(f"[compile] {a.tag}: {compile_s:.2f}s")

    #memory usage 
    mem = model.memory
    kib = lambda b: b / 1024
    print(f"[memory] activations peak {kib(mem['peak_as_compiled_bytes']):.1f} KiB as compiled "
          f"(liveness bound {kib(mem['peak_liveness_bytes']):.1f} KiB, {mem['alloc_count']} buffers) | "
          f"weights {kib(mem['weights_bytes']):.1f} KiB | io {kib(mem['io_bytes']):.1f} KiB")

    # 2. verify (L3) -- a fast wrong model must never get a latency number
    ver = verify.check(model, a.ref, n=a.n_verify, rel_tol=a.rel_tol, max_flips=a.max_flips)
    if ver["n"] < ver["n_total"]:
        print(f"[verify] NOTE: subset, {ver['n']} of {ver['n_total']} reference samples")
    print(f"[verify] n={ver['n']} rel {ver['rel_diff']:.2e} flips {ver['pred_flips']} "
          f"top1 {ver['top1_compiled']:.2f} (ref {ver['top1_ref']:.2f}) -> {'PASS' if ver['pass'] else 'FAIL'}")

    mlir_sha = sha256(a.mlir)
    result = {
        "tag": a.tag,
        "model": a.model,
        "files": {"mlir": a.mlir, "mlir_sha256": mlir_sha, "ref": a.ref, "ref_sha256": sha256(a.ref),
                  "provenance": provenance(a.model, a.mlir, mlir_sha)},
        "env": env.collect(PIPELINE),
        "compile_seconds": compile_s,
        "opt_level": a.opt_level,
        "verify": ver,
        "timing": None,
        "valid": ver["pass"],
    }

    # 3. timing (only for verified models unless --force)
    if ver["pass"] or a.force:
        x = verify.load_ref(a.ref)[0][:1].copy()                    # one fixed test image, [1,3,32,32]

        model.set_input(x)                                          # kernel path must agree with call path
        if not np.array_equal(np.array(model.run_prepared(), copy=True), model(x)):
            raise RuntimeError("run_prepared and __call__ disagree; descriptor setup is broken")

        e2e = timing.measure(model, x, warmup=a.warmup, runs=a.runs)               # incl. marshalling
        kern = timing.measure(model.run_prepared, x, warmup=a.warmup, runs=a.runs)  # pre-built descriptors
        result["timing"] = {
            "end_to_end": e2e,
            "kernel": kern,
            "marshalling_us": (e2e["median_ms"] - kern["median_ms"]) * 1e3,
        }
        print(f"[timing] kernel median {kern['median_ms']:.3f} ms (IQR {kern['iqr_ms']:.3f}) | "
              f"end-to-end {e2e['median_ms']:.3f} ms | marshalling "
              f"{result['timing']['marshalling_us']:.1f} us | python floor {kern['call_overhead_us']:.2f} us")
    else:
        print("[timing] skipped: verification failed (use --force to time anyway; result marked invalid)")

    # 4. save
    out = RESULTS / a.model / f"{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"[save] {out}")
    sys.exit(0 if ver["pass"] else 1)


if __name__ == "__main__":
    main()