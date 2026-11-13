"""Model-level L2: are two compiled variants bit-identical on the same stored inputs?

Exit code 0 only if every output element is bitwise equal (with --allow-signed-zero:
value-equal, so -0.0 == +0.0 is accepted) and all outputs are finite. Otherwise 1.

Usage:
  python benchmark/compare.py compiler/ir/resnet8/T3/ternary.linalg-on-tensors.mlir \\
      compiler/ir/resnet8/T3/ternary_A.linalg-on-tensors.mlir \\
      runs/resnet8_qat/resnet8_ternary_folded_ref.npz [--n 1000] [--json out.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compile import CompiledModel  # noqa: E402
from verify import load_ref, run_all  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="baseline linalg-on-tensors .mlir (usually the stock export)")
    p.add_argument("b", help="variant linalg-on-tensors .mlir (pass output)")
    p.add_argument("ref", help="*_ref.npz or *_ref1k.npz; only its inputs are used")
    p.add_argument("--n", type=int, default=None, help="first N inputs only (default: all)")
    p.add_argument("--allow-signed-zero", action="store_true",
                   help="accept value-equal outputs that differ only in the sign of zero")
    p.add_argument("--json", default=None, help="also write the numbers to this file")
    a = p.parse_args()

    x = load_ref(a.ref)[0]
    if a.n is not None:
        x = x[:a.n]
    ya = run_all(CompiledModel(a.a), x)
    yb = run_all(CompiledModel(a.b), x)

    finite = bool(np.isfinite(ya).all() and np.isfinite(yb).all())
    d = np.abs(ya - yb)
    value_eq = float((ya == yb).mean())                                   # -0.0 == +0.0 here
    bit_eq = float((ya.view(np.uint32) == yb.view(np.uint32)).mean())
    passed = finite and (value_eq == 1.0 if a.allow_signed_zero else bit_eq == 1.0)

    print(f"n={len(x)}  max|A-B| = {d.max():.3e}  finite={finite}")
    print(f"value-equal elements:   {value_eq * 100:.4f}%")
    print(f"bitwise-equal elements: {bit_eq * 100:.4f}%")
    print(f"[L2] {'PASS' if passed else 'FAIL'} ({'value' if a.allow_signed_zero else 'bitwise'} equality)")

    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"a": a.a, "b": a.b, "ref": a.ref, "n": int(len(x)), "finite": finite,
                                   "max_abs_diff": float(d.max()), "value_equal": value_eq,
                                   "bitwise_equal": bit_eq, "allow_signed_zero": a.allow_signed_zero,
                                   "pass": passed}, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
