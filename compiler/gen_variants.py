"""Generate every rewritten IR variant with fixed, named pass options, and record provenance.

  compiler/ir/<model>/{FP32,T3}/<prefix>.linalg-on-tensors.mlir     stock (import_mlir.py)
  compiler/ir/<model>/{FP32,T3}/<prefix>_<V>.linalg-on-tensors.mlir  ternary-opt output
  compiler/ir/<model>/manifest.json                                 one entry per file (key = repo-relative path)

compiler/ir/ is gitignored; the manifest is the record of how each file was made, and
benchmark/bench.py copies the matching entry into every result JSON.

Usage (after `source ~/mlir_env.sh`, from the repo root):
  python compiler/gen_variants.py                              # all models, all variants
  python compiler/gen_variants.py --models resnet8 --variants A B
  python compiler/gen_variants.py --import                     # also re-import the stock IR from .pt2
  python compiler/gen_variants.py --register-only              # hash existing files into the manifest
"""
import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

REPO = Path(__file__).resolve().parents[1]
IR = REPO / "compiler" / "ir"
TERNARY_OPT = REPO / "compiler" / "build" / "bin" / "ternary-opt"
STAGE = "linalg-on-tensors"

# model -> base -> (.pt2 that import_mlir.py reads, output prefix under compiler/ir/<model>/)
MODELS: Dict[str, Dict[str, tuple]] = {
    "resnet8": {
        "fp32": ("runs/resnet8_fp32/resnet8_fp32.pt2", "FP32/fp32"),
        "ternary": ("runs/resnet8_qat/resnet8_ternary_folded.pt2", "T3/ternary"),
    },
    "mobilenetv3": {
        "fp32": ("runs/mobilenetv3_small_fp32/mobilenetv3_small_fp32.pt2", "FP32/fp32"),
        "ternary": ("runs/mobilenetv3_small_qat/mobilenetv3_small_ternary_folded.pt2", "T3/ternary"),
    },
    "resnet18": {
        "fp32": ("runs/resnet18_fp32/resnet18_fp32.pt2", "FP32/fp32"),
        "ternary": ("runs/resnet18_qat/resnet18_ternary_folded.pt2", "T3/ternary"),
    },
}

# variant -> (base model, ternary-conv-rewrite options). Every option is spelled out, so a later
# change of a pass default cannot silently change what a variant means.
# Variant keys = benchmark tags. Hybrid (restructure-dense=true) is the default; *_nohybrid leave
# non-ternary convs stock. chain-slices matches how the existing results were produced: A family
# with the insert_slice chain, B family with concat (only B's dense convs use it).
# *fused = + fuse-epilogue (per-channel scale/bias and a trailing ReLU inside the conv body).
VARIANTS: Dict[str, tuple] = {
    "A":          ("ternary", "strategy=unrolled skip-zeros=true restructure-dense=true chain-slices=true fuse-epilogue=false"),
    "Afused":     ("ternary", "strategy=unrolled skip-zeros=true restructure-dense=true chain-slices=true fuse-epilogue=true"),
    "A_nohybrid": ("ternary", "strategy=unrolled skip-zeros=true restructure-dense=false chain-slices=true fuse-epilogue=false"),
    "Adense":     ("ternary", "strategy=unrolled skip-zeros=false restructure-dense=false chain-slices=true fuse-epilogue=false"),
    "B":          ("ternary", "strategy=table skip-zeros=true restructure-dense=true chain-slices=false fuse-epilogue=false"),
    "Bfused":     ("ternary", "strategy=table skip-zeros=true restructure-dense=true chain-slices=false fuse-epilogue=true"),
    "B_nohybrid": ("ternary", "strategy=table skip-zeros=true restructure-dense=false chain-slices=false fuse-epilogue=false"),
    "B2":          ("ternary", "strategy=table-tm skip-zeros=true restructure-dense=true chain-slices=false fuse-epilogue=false"),
    "B2fused":     ("ternary", "strategy=table-tm skip-zeros=true restructure-dense=true chain-slices=false fuse-epilogue=true"),
    "B2_nohybrid": ("ternary", "strategy=table-tm skip-zeros=true restructure-dense=false chain-slices=false fuse-epilogue=false"),
    "B0rw":       ("fp32",    "strategy=unrolled skip-zeros=true restructure-dense=true chain-slices=true fuse-epilogue=false"),
    "B0fused":    ("fp32",    "strategy=unrolled skip-zeros=true restructure-dense=true chain-slices=true fuse-epilogue=true"),
}
POST = "cse"   # run after the rewrite; all existing variants were produced this way


def pipeline(opts: str) -> str:
    return f"builtin.module(func.func(ternary-conv-rewrite{{{opts} report=true}}),{POST})"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path) -> str:
    return str(p.resolve().relative_to(REPO))


def git_state() -> dict:
    def run(*cmd: str) -> Optional[str]:
        try:
            return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    return {"git_commit": run("git", "rev-parse", "--short", "HEAD"),
            "git_dirty": bool(run("git", "status", "--porcelain", "--", "compiler/lib", "compiler/include"))}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def load_manifest(model: str) -> dict:
    p = IR / model / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_manifest(model: str, m: dict) -> None:
    p = IR / model / "manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(sorted(m.items())), indent=2) + "\n")


def stock_path(model: str, base: str) -> Path:
    return IR / model / f"{MODELS[model][base][1]}.{STAGE}.mlir"


def variant_path(model: str, variant: str) -> Path:
    base = VARIANTS[variant][0]
    return IR / model / f"{MODELS[model][base][1]}_{variant}.{STAGE}.mlir"


def do_import(model: str, base: str, manifest: dict) -> None:
    pt2, prefix = MODELS[model][base]
    out = IR / model / prefix
    cmd = [sys.executable, str(REPO / "compiler" / "import_mlir.py"), "--pt2", pt2, "--out", rel(out),
           "--stages", STAGE]
    print(f"[import] {' '.join(cmd[1:])}")
    subprocess.run(cmd, cwd=REPO, check=True)
    path = stock_path(model, base)
    manifest[rel(path)] = {"variant": "stock", "base": base, "sha256": sha256(path),
                           "source": pt2, "source_sha256": sha256(REPO / pt2),
                           "cmd": " ".join(["python"] + [rel(Path(cmd[1]))] + cmd[2:]),
                           "generated_utc": now(), **git_state()}


def register_stock(model: str, base: str, manifest: dict) -> None:
    """Stock file made before the manifest existed: record its hash and the .pt2 it comes from."""
    path = stock_path(model, base)
    key = rel(path)
    digest = sha256(path)
    old = manifest.get(key)
    if old and old.get("sha256") == digest:
        return
    pt2 = MODELS[model][base][0]
    manifest[key] = {"variant": "stock", "base": base, "sha256": digest, "source": pt2,
                     "source_sha256": sha256(REPO / pt2) if (REPO / pt2).exists() else None,
                     "cmd": f"python compiler/import_mlir.py --pt2 {pt2} --out {rel(IR / model / MODELS[model][base][1])}"
                            f" --stages {STAGE}",
                     "generated_utc": None, "note": "registered, not regenerated (re-run with --import to regenerate)"}


def do_variant(model: str, variant: str, manifest: dict, register_only: bool) -> None:
    base, opts = VARIANTS[variant]
    src, out = stock_path(model, base), variant_path(model, variant)
    pipe = pipeline(opts)
    cmd = [rel(TERNARY_OPT), rel(src), f"--pass-pipeline={pipe}", "-o", rel(out)]
    entry = {"variant": variant, "base": base, "options": opts, "post": POST,
             "source": rel(src), "source_sha256": sha256(src),
             "ternary_opt_sha256": sha256(TERNARY_OPT),
             "cmd": " ".join(cmd[:2] + [f"'{cmd[2]}'"] + cmd[3:])}
    if register_only:
        if not out.exists():
            print(f"[skip]   {rel(out)} does not exist")
            return
        entry.update(sha256=sha256(out), generated_utc=None,
                     note="registered, not regenerated: options assumed from the variant name")
        manifest[rel(out)] = entry
        return

    report = out.with_name(out.name.replace(f".{STAGE}.mlir", ".report.txt"))
    print(f"[opt]    {model}/{variant}: {opts}")
    with open(report, "w") as err:
        subprocess.run(cmd, cwd=REPO, check=True, stderr=err)
    entry.update(sha256=sha256(out), report=rel(report), generated_utc=now(), **git_state())
    old = manifest.get(rel(out))
    if old and old.get("sha256") and old["sha256"] != entry["sha256"]:
        print(f"         NOTE: output changed (was {old['sha256'][:16]}, now {entry['sha256'][:16]})")
    manifest[rel(out)] = entry
    print(f"         -> {rel(out)}  sha256 {entry['sha256'][:16]}  "
          f"({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--import", dest="do_import", action="store_true",
                   help="re-import the stock IR from the .pt2 files (needs torch + torch_mlir)")
    p.add_argument("--register-only", action="store_true",
                   help="do not run anything; hash existing files into the manifest")
    a = p.parse_args()

    if not a.register_only and not TERNARY_OPT.exists():
        sys.exit(f"{rel(TERNARY_OPT)} not built: cmake -G Ninja -S compiler -B compiler/build && "
                 f"ninja -C compiler/build ternary-opt")

    for model in a.models:
        manifest = load_manifest(model)
        bases = sorted({VARIANTS[v][0] for v in a.variants} | ({"fp32", "ternary"} if a.do_import else set()))
        for base in bases:
            if a.do_import and not a.register_only:
                do_import(model, base, manifest)
            elif stock_path(model, base).exists():
                register_stock(model, base, manifest)
            else:
                sys.exit(f"missing {rel(stock_path(model, base))}: run with --import")
        for v in a.variants:
            do_variant(model, v, manifest, a.register_only)
            save_manifest(model, manifest)          # save after each variant: big models take long
        save_manifest(model, manifest)
        print(f"[manifest] {rel(IR / model / 'manifest.json')}")


if __name__ == "__main__":
    main()
