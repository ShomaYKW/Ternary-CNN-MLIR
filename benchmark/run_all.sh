#!/bin/bash
#SBATCH -p batch
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -J ternary-bench
#SBATCH -o benchmark/logs/run_all-%j.log
#
# Full benchmark grid in ONE job, so every latency comes from the same node:
#   for each model: L3 bench (bench.py) of every variant, then L2 bit-exactness (compare.py)
#   of every rewritten variant against its stock baseline.
#
# Submit from the repo root (logs go to benchmark/logs/):
#   sbatch benchmark/run_all.sh                       # all models, all variants
#   sbatch benchmark/run_all.sh resnet8 mobilenetv3   # some models
#   VARIANTS="A B" sbatch benchmark/run_all.sh        # some variants (tags below)
# Default grid:
#   resnet8:              B0 B1 B0rw B0fused A Afused A_nohybrid B Bfused B_nohybrid B2 B2fused B2_nohybrid
#   mobilenetv3/resnet18: B0 B1 B Bfused B_nohybrid B2 B2fused B2_nohybrid
#                         (unrolled IR -- A family, B0rw/B0fused -- is too large to compile there)
# L2 (compare.py) gates every rewritten variant except *fused, which only need L3 (reference); their
# L2 result is still written to L2_<tag>.json.
# Environment knobs:
#   GEN=1             first run compiler/gen_variants.py for variants whose IR is missing
#   SKIP_EXISTING=1   do not re-run cells that already have a result JSON
#   N_VERIFY_R18=N    ResNet-18 verify/compare subset (default 1000; "all" for the full 10k, ~1.6 h per variant)
#   NO_L2=1           skip the compare.py step
set -uo pipefail

REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$REPO"
mkdir -p benchmark/logs
source "$HOME/mlir_env.sh" >/dev/null 2>&1

MODELS=("$@"); [ ${#MODELS[@]} -eq 0 ] && MODELS=(resnet8 mobilenetv3 resnet18)
R8_VARS="B0 B1 B0rw B0fused A Afused A_nohybrid B Bfused B_nohybrid B2 B2fused B2_nohybrid"
BIG_VARS="B0 B1 B Bfused B_nohybrid B2 B2fused B2_nohybrid"
N_VERIFY_R18=${N_VERIFY_R18:-1000}

# One core: the first CPU this job may use (taskset -c 0 fails if core 0 is not allocated).
CPU=$(python -c "import os; print(min(os.sched_getaffinity(0)))")
echo "[run_all] host $(hostname)  job ${SLURM_JOB_ID:-none}  cpu $CPU  models ${MODELS[*]}  variants ${VARIANTS:-default}"

declare -A SUFFIX=([resnet8]=resnet8 [mobilenetv3]=mnv3 [resnet18]=r18)
declare -A RUN=([resnet8]=resnet8 [mobilenetv3]=mobilenetv3_small [resnet18]=resnet18)

# variant -> IR file (relative to compiler/ir/<model>/), and which reference it is checked against
ir_of() {
  case $1 in
    B0)   echo FP32/fp32.linalg-on-tensors.mlir ;;
    B0rw|B0fused) echo "FP32/fp32_$1.linalg-on-tensors.mlir" ;;
    B1)   echo T3/ternary.linalg-on-tensors.mlir ;;
    *)    echo "T3/ternary_$1.linalg-on-tensors.mlir" ;;
  esac
}
base_of() { case $1 in B0*) echo B0 ;; *) echo B1 ;; esac; }
gen_name() { echo "$1"; }

FAILED=()
for model in "${MODELS[@]}"; do
  sfx=${SUFFIX[$model]}; run=${RUN[$model]}
  ref_fp32=runs/${run}_fp32/${run}_fp32_ref.npz
  ref_t3=runs/${run}_qat/${run}_ternary_folded_ref.npz
  nflag=(); [ "$model" = resnet18 ] && [ "$N_VERIFY_R18" != all ] && nflag=(--n-verify "$N_VERIFY_R18")
  cflag=(); [ "$model" = resnet18 ] && [ "$N_VERIFY_R18" != all ] && cflag=(--n "$N_VERIFY_R18")
  default_vars=$BIG_VARS; [ "$model" = resnet8 ] && default_vars=$R8_VARS
  read -r -a VARS <<< "${VARIANTS:-$default_vars}"

  for v in "${VARS[@]}"; do
    ir=compiler/ir/$model/$(ir_of "$v")
    tag=${v}_${sfx}
    ref=$ref_t3; [ "$(base_of "$v")" = B0 ] && ref=$ref_fp32

    if [ ! -f "$ir" ] && [ "${GEN:-0}" = 1 ] && [ "$v" != B0 ] && [ "$v" != B1 ]; then
      echo "[run_all] generating $model/$(gen_name "$v")"
      python compiler/gen_variants.py --models "$model" --variants "$(gen_name "$v")" || { FAILED+=("gen:$tag"); continue; }
    fi
    if [ ! -f "$ir" ]; then
      echo "[run_all] SKIP $tag: $ir missing (GEN=1 to generate)"; FAILED+=("missing:$tag"); continue
    fi
    if [ "${SKIP_EXISTING:-0}" = 1 ] && [ -f "benchmark/results/$model/$tag.json" ]; then
      echo "[run_all] SKIP $tag: result exists"; continue
    fi

    echo "=== [L3] $tag  ($ir)"
    taskset -c "$CPU" python benchmark/bench.py --model "$model" --tag "$tag" --mlir "$ir" --ref "$ref" \
      "${nflag[@]}" || FAILED+=("L3:$tag")

    base=$(base_of "$v")
    if [ "${NO_L2:-0}" != 1 ] && [ "$v" != "$base" ]; then
      echo "=== [L2] $tag vs ${base}_${sfx}"
      taskset -c "$CPU" python benchmark/compare.py "compiler/ir/$model/$(ir_of "$base")" "$ir" "$ref" \
        "${cflag[@]}" --json "benchmark/results/$model/L2_${tag}.json" \
        || { case $v in *fused) echo "[run_all] L2 differs for $tag (informational: fused variants need L3 only)" ;;
                          *) FAILED+=("L2:$tag") ;; esac; }
    fi
  done
done

if [ ${#FAILED[@]} -gt 0 ]; then
  echo "[run_all] FAILED/SKIPPED: ${FAILED[*]}"; exit 1
fi
echo "[run_all] all cells passed"
