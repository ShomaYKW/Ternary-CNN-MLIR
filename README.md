# Ternary CNNs for CIFAR-10 
Ternary-weight CNNs co-designed with a custom MLIR lowering. The repository has two parts: the PyTorch
side (FP32 training, ternary QAT, evaluation, `torch.export`) and the compiler side (`compiler/`: the
`ternary-opt` conv-rewrite pass; `benchmark/`: lowering, verification and timing).

Every weight in a ternarized layer is `-α`, `0` or `+α` (one FP32 `α` per output channel, TWN-style).
Activations, BatchNorm and biases stay FP32. For the full design, the accuracy-retention measures and
results, see [train/QAT_design.md](train/QAT_design.md).

## Results

`t = 0.7`, per-channel `α`, first and last layers FP32, depthwise and SE layers ternary. Test top-1 on the
10k CIFAR-10 test set, with checkpoints chosen on validation.

| Model | FP32 | Ternary | FP32 size | Ternary size (2-bit packed) |
|---|---|---|---|---|
| ResNet-18 | 95.12% | 95.22% | 44.70 MB | 2.87 MB (15.6x) |
| ResNet-8 | 86.94% | 84.68% | 311.8 KB | 27.0 KB (11.6x) |
| MobileNetV3-Small | 87.55% | 76.09% | 6.11 MB | 0.52 MB (11.7x) |

All three models export with `torch.export`, and the exported outputs match the QAT model to within
1.5e-6.

## Repository layout

```
main.py                 full pipeline: FP32 -> QAT -> test eval -> export, for each model
data/dataloader.py      CIFAR-10 loaders: 45k train / 5k val (split seed 0) / 10k test
model/resnet.py         ResNet-8 (MLPerf Tiny) and ResNet-18 (CIFAR stem: 3x3 stride 1, no maxpool)
model/mobilnet.py       MobileNetV3-Small (torchvision, stem stride 1 for 32x32 input)
train/ternary.py        TWN ternarizer, TernaryConv2d / TernaryLinear, ternarize_model, freeze_ternary
train/train.py          one training run (FP32 or QAT), configured by YAML and/or --set overrides
train/eval.py           test accuracy, size, per-layer sparsity / alpha stats, value check -> eval.json
train/export.py         freeze ternary weights, check outputs, torch.export -> .pt2
train/QAT_design.md     design document
compiler/               ternary-opt (TernaryConvRewrite pass), import_mlir.py, gen_variants.py
benchmark/              compile/verify/time one variant (bench.py), L2 bit-exactness (compare.py), grid (run_all.sh)
```

## Compiler and benchmarks

Use the MLIR environment instead of `~/myenv`: `source ~/mlir_env.sh`.

```bash
cmake -G Ninja -S compiler -B compiler/build && ninja -C compiler/build ternary-opt
python compiler/gen_variants.py                 # IR variants + compiler/ir/<model>/manifest.json
sbatch benchmark/run_all.sh                     # all models x variants on one node -> benchmark/results/<model>/
```

## Setup

Requirements: Python 3.12, `torch`, `torchvision`, `pyyaml`, `numpy`. A CUDA GPU is used automatically if
available.

On the cluster, load the Python module before activating the virtual environment. Without it, `import
torch` fails with `libffi.so.8: cannot open shared object file`.

```bash
module load Python/3.12.3-GCCcore-13.3.0
source ~/myenv/bin/activate
cd ~/ternary-cnn-mlir          # run every command below from the repo root
```

### Dataset

The loaders never download CIFAR-10. By default they read from the repo's `data/` folder: put
`cifar-10-python.tar.gz` there, and it is extracted to `data/cifar-10-batches-py/` on the first run.
Relative `data_root` paths are resolved against the repo root, so commands work from any directory.

The commands below pass the location explicitly with `--set data_root=$DATA`. With the default location you
can drop that flag:

```bash
DATA=data        # or any folder containing cifar-10-python.tar.gz or cifar-10-batches-py/
```

If you don't have the archive yet, download it once:
`python -c "import torchvision; torchvision.datasets.CIFAR10('data', download=True)"`.

## Running

### Full pipeline (all three models)

```bash
python main.py --set data_root=$DATA
```

For each model this runs FP32 training (lr 0.1, 200 epochs), ternary QAT from the best FP32 checkpoint
(lr 0.01, 100 epochs, no weight decay on latent weights), test evaluation of both, and export. Training
stages that already finished are skipped, so the same command resumes an interrupted pipeline.

One model only, or a quick smoke test (use a separate `--runs` folder so the 1-epoch checkpoints are not
mistaken for finished runs later):

```bash
python main.py --models resnet8 --set data_root=$DATA
python main.py --models resnet8 --fp32_epochs 1 --qat_epochs 1 --runs runs_smoke --set data_root=$DATA
```

`main.py` options: `--models`, `--runs` (output root, default `runs`), `--fp32_epochs`, `--fp32_lr`,
`--qat_epochs`, `--qat_lr`, `--latent_wd`, `--config` (base YAML) and `--set key=value` (applied to both
stages).

### Individual steps

The same runs, one step at a time (shown for ResNet-8; use `resnet18` or `mobilenetv3_small` for the
others):

```bash
# 1. FP32 from scratch
python train/train.py --set model=resnet8 --set mode=fp32 --set data_root=$DATA \
  --set out_dir=runs/resnet8_fp32

# 2. Ternary QAT from the best FP32 checkpoint
python train/train.py --set model=resnet8 --set mode=qat --set data_root=$DATA \
  --set fp32_ckpt=runs/resnet8_fp32/best.pt --set epochs=100 --set lr=0.01 \
  --set latent_weight_decay=0 --set out_dir=runs/resnet8_qat

# 3. Test evaluation -> runs/resnet8_qat/eval.json
python train/eval.py --ckpt runs/resnet8_qat/best.pt --data_root $DATA

# 4. Freeze + torch.export -> runs/resnet8_qat/resnet8_ternary.pt2
python train/export.py --ckpt runs/resnet8_qat/best.pt
```

### Configuration

`train/train.py` reads its built-in defaults, then an optional YAML file (`--config file.yaml`), then any
`--set dotted.key=value` overrides, in that order. Values are parsed as YAML (`1e-3`, `true`, `null`). The
main keys:

| Key | Default | Meaning |
|---|---|---|
| `model` | `resnet8` | `resnet8`, `resnet18` or `mobilenetv3_small` |
| `mode` | `fp32` | `fp32` or `qat` |
| `fp32_ckpt` | `null` | FP32 checkpoint to start QAT from (required for `qat`) |
| `epochs`, `lr`, `batch_size` | `200`, `0.1`, `128` | cosine schedule over `epochs` |
| `momentum`, `nesterov`, `weight_decay` | `0.9`, `false`, `5e-4` | SGD |
| `latent_weight_decay` | `null` | QAT weight decay on latent ternary weights (`null` = same as `weight_decay`) |
| `amp` | `false` | fp16 autocast (faster, but activations are no longer FP32) |
| `seed` | `0` | seeds Python, NumPy, torch and the shuffle order |
| `ternary.t` | `0.7` | threshold: `delta = t * mean(abs(w))` |
| `ternary.alpha` | `per_channel` | `per_channel` or `per_layer` |
| `ternary.keep_first_fp32` | `true` | keep the stem conv FP32 |
| `ternary.keep_last_fp32` | `true` | keep the classifier FP32 |
| `ternary.keep_depthwise_fp32` | `false` | keep depthwise convs FP32 (MobileNetV3) |
| `ternary.keep_se_fp32` | `false` | keep squeeze-excitation convs FP32 (MobileNetV3) |

## Ablations

These start from the FP32 checkpoints of the full pipeline. Select on validation (`log.csv`, `best.pt`)
and run `train/eval.py` on the test set only for the final choice.

```bash
QAT="--set mode=qat --set epochs=100 --set lr=0.01 --set latent_weight_decay=0 --set data_root=$DATA"

# ResNet-8: threshold t
for t in 0.5 0.6 0.7 0.8 0.9; do
  python train/train.py $QAT --set model=resnet8 --set fp32_ckpt=runs/resnet8_fp32/best.pt \
    --set ternary.t=$t --set out_dir=runs/ablate/resnet8_t$t
done

# ResNet-8: first and last layers ternary (default keeps them FP32)
python train/train.py $QAT --set model=resnet8 --set fp32_ckpt=runs/resnet8_fp32/best.pt \
  --set ternary.keep_first_fp32=false --set ternary.keep_last_fp32=false \
  --set out_dir=runs/ablate/resnet8_all_ternary

# MobileNetV3-Small: depthwise FP32 (default: ternary)
python train/train.py $QAT --set model=mobilenetv3_small --set fp32_ckpt=runs/mobilenetv3_small_fp32/best.pt \
  --set ternary.keep_depthwise_fp32=true --set out_dir=runs/ablate/mbv3_dw_fp32

# MobileNetV3-Small: SE FP32 (default: ternary)
python train/train.py $QAT --set model=mobilenetv3_small --set fp32_ckpt=runs/mobilenetv3_small_fp32/best.pt \
  --set ternary.keep_se_fp32=true --set out_dir=runs/ablate/mbv3_se_fp32
```

## Outputs

| Path | Contents |
|---|---|
| `runs/<model>_{fp32,qat}/best.pt`, `last.pt` | best-on-validation and last checkpoints (weights, epoch, val accuracy, config) |
| `runs/<model>_{fp32,qat}/config.json` | the full config used for the run |
| `runs/<model>_{fp32,qat}/log.csv` | per epoch: lr, train loss / accuracy, val loss / accuracy, seconds |
| `runs/<model>_{fp32,qat}/eval.json` | test top-1, parameter count, sizes, per-layer sparsity and `α` / `delta` stats, `{-α, 0, +α}` check |
| `runs/<model>_qat/<model>_ternary.pt2` | `torch.export` ExportedProgram, batch 1, input 1x3x32x32, for the MLIR stage |
| `runs/summary.json` | headline numbers for all models (written by `main.py`) |

Load an exported model with `ep = torch.export.load("runs/resnet8_qat/resnet8_ternary.pt2")`, then call
`ep.module()(x)`. Inputs must be normalized with the CIFAR-10 mean and std in `data/dataloader.py`;
normalization is not part of the exported graph.
