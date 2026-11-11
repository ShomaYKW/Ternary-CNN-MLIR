"""Model-level L2: are two compiled variants bit-identical on the same stored inputs?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compile import CompiledModel  # noqa: E402
from verify import load_ref, run_all  # noqa: E402

a_path, b_path, ref_path = sys.argv[1:4]
x = load_ref(ref_path)[0]
ya = run_all(CompiledModel(a_path), x)
yb = run_all(CompiledModel(b_path), x)

d = np.abs(ya - yb)
print(f"n={len(x)}  max|A-B| = {d.max():.3e}")
print(f"value-equal elements:   {(ya == yb).mean() * 100:.4f}%")                     # -0.0 == +0.0 here
print(f"bitwise-equal elements: {(ya.view(np.uint32) == yb.view(np.uint32)).mean() * 100:.4f}%")