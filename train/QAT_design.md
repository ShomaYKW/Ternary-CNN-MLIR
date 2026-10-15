# Ternary QAT: design and results

This document explains how we turn a trained FP32 CNN into a ternary-weight CNN for CIFAR-10. It covers the
design idea, how the training works, what we do to keep accuracy, and what the pipeline produces for the
MLIR stage that follows.

Code: [`train/ternary.py`](ternary.py) (quantizer and layers), [`train/train.py`](train.py)
(training loop), [`train/eval.py`](eval.py), [`train/export.py`](export.py), and
[`main.py`](../main.py), which runs everything end to end.

## 1. Design idea

**Only the weights are ternary.** Every weight in a ternarized conv or linear layer becomes one of
three values, `-α`, `0` or `+α`, where `α` is one FP32 scale per output channel. Activations, BatchNorm and
biases stay FP32. This keeps the change confined to the weight tensors, which is what the custom MLIR
lowering needs to exploit: a ternary convolution can be computed with additions, subtractions and skips
instead of multiplications, followed by one multiply by `α` per output channel.

**Quantization-aware training (QAT), not post-training quantization.** Simply rounding a trained FP32
model to ternary loses a lot of accuracy. Instead, we fine-tune with the ternary weights in the forward
pass, so the network learns to work with them.

**TWN-style ternarization** (Ternary Weight Networks, Li et al. 2016). For a weight tensor `w`:

```
delta = t * mean(|w|)                         threshold, t = 0.7 by default
w_t   = alpha * sign(w) * 1[|w| > delta]      ternary weight
alpha = mean(|w|) over weights with |w| > delta
```

Weights with magnitude below `delta` become zero; the rest keep their sign and are scaled to `alpha`.
`t` controls the trade-off: a larger `t` gives more zeros (sparser, cheaper) but a coarser approximation.

## 2. How the training works

### Two stages

1. **FP32 from scratch.** SGD (momentum 0.9), lr 0.1, weight decay 5e-4, cosine schedule, 200 epochs,
   batch 128.
2. **Ternary QAT.** Load the best FP32 checkpoint, swap the layers to ternary, then fine-tune with SGD,
   lr 0.01, cosine schedule, 100 epochs.

The data split is fixed (45k train / 5k val with seed 0 / 10k test). Checkpoints are chosen on validation
accuracy; the test set is used only once, at the end, by `eval.py`.

### Latent weights and the straight-through estimator

Each ternary layer (`TernaryConv2d`, `TernaryLinear`) is a subclass of the PyTorch layer it replaces and
still holds an ordinary **FP32 latent weight**. On every forward pass:

1. `delta` and `alpha` are recomputed from the current latent weight.
2. The ternary weight `w_t` is built and used for the convolution.

Ternarization has zero gradient almost everywhere, so we use a **straight-through estimator (STE)**: the
backward pass treats ternarization as the identity, and the gradient lands on the latent weight unchanged.
In code this is one line:

```python
return w + (w_t - w).detach()   # forward value: w_t, gradient w.r.t. w: identity
```

Small gradient updates accumulate in the FP32 latent weights. A weight's ternary value only changes when
its latent value crosses the threshold, so training stays stable even though `w_t` is discrete.

### Layer swapping

`ternarize_model(model, cfg)` walks the model and replaces each `Conv2d` / `Linear` with its ternary
version. It shares the existing weight tensor, so the FP32 checkpoint becomes the starting latent weight
with no copying. Parameter names are unchanged, which means a QAT checkpoint can be reloaded by building
the FP32 architecture, calling `ternarize_model` with the saved config, and loading the state dict.

Which layers stay FP32 is controlled by four flags, applied through a shared `layer_tags()` function:

| Flag | Layer it keeps in FP32 | Default |
|---|---|---|
| `keep_first_fp32` | stem conv (first weighted layer) | `true` |
| `keep_last_fp32` | final classifier `Linear` | `true` |
| `keep_depthwise_fp32` | depthwise convs (MobileNetV3) | `false` |
| `keep_se_fp32` | squeeze-excitation convs (MobileNetV3) | `false` |

## 3. What we did to retain accuracy

- **Start QAT from the best FP32 model,** not from random weights. The network begins close to a good
  solution, and QAT only has to adapt it to ternary weights.
- **Per-output-channel `α` and `delta`** (the default; per-layer is available as an option). Channels in
  the same layer can have very different weight magnitudes, and a single scale would crush the small
  ones. The cost is one FP32 value per output channel.
- **Keep the first and last layers in FP32.** The stem conv sees raw pixels and has only 3 input channels,
  and the classifier directly produces the logits. Both are tiny (1.4% of ResNet-8's parameters and
  0.06% of ResNet-18's), but they matter disproportionately for accuracy.
- **Lower learning rate (0.01) with a cosine schedule** for QAT. A large learning rate would make many
  latent weights flip across the threshold on every step.
- **No weight decay on the latent ternary weights** (`latent_weight_decay = 0`); BatchNorm parameters and
  biases keep 5e-4. Weight decay shrinks weights toward zero, which pushes more of them below `delta`.
  That fights the ternarization.
- **BatchNorm stays FP32 and keeps training.** It re-normalizes the outputs of the ternary convolutions,
  absorbing the change in their scale and distribution.
- **Best-on-validation checkpoint selection,** which matters for MobileNetV3 (see below).

## 4. What it produces

For each model, `python main.py` writes:

| Path | Contents |
|---|---|
| `runs/<model>_fp32/`, `runs/<model>_qat/` | `best.pt` (best validation accuracy), `last.pt`, `config.json` (the full config used), `log.csv` (per-epoch lr, train loss / accuracy, val loss / accuracy, time) |
| `runs/<model>_*/eval.json` | test top-1, parameter count, FP32 vs 2-bit-packed size, per-layer sparsity, per-layer `α` and `delta` statistics, all-zero channel count, and a check that every ternary weight is exactly `-α`, `0` or `+α` |
| `runs/<model>_qat/<model>_ternary.pt2` | the `torch.export` program (batch 1, input 1x3x32x32) for the MLIR stage |
| `runs/summary.json` | headline numbers for all models |

**Size accounting.** The FP32 size counts every parameter at 4 bytes. The ternary size counts each
ternary weight at 2 bits (packed), plus 4 bytes per `α`, plus 4 bytes for every parameter that stays FP32
(first/last layers, BatchNorm, biases).

**Export.** `export.py` freezes the model: each ternary layer is replaced by a plain `Conv2d` / `Linear`
whose weight is the fixed `w_t`, so the exported graph contains no quantizer ops. It then checks:

- the frozen weights contain only `-α`, `0` and `+α`;
- the frozen and the exported model give the same outputs as the QAT model (max absolute difference,
  tolerance 1e-5).

## 5. Results

All runs used the defaults above: `t = 0.7`, per-channel `α`, first and last layers in FP32, depthwise and
SE layers ternary.

| Model | FP32 test top-1 | Ternary test top-1 | Change | FP32 size | Ternary size | Compression | Ternary sparsity |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 95.12% | 95.22% | +0.10 | 44.70 MB | 2.87 MB | 15.6x | 47.0% |
| ResNet-8 | 86.94% | 84.68% | -2.26 | 311.8 KB | 27.0 KB | 11.6x | 52.8% |
| MobileNetV3-Small | 87.55% | 76.09% | -11.46 | 6.11 MB | 0.52 MB | 11.7x | 47.4% |

Other checks:

- Every ternary layer of every model passed the `{-α, 0, +α}` check, and no output channel was entirely
  zeroed.
- Export passed for all three models. The max absolute difference between the exported and QAT outputs was
  4.8e-7 (ResNet-18), 9.5e-7 (ResNet-8) and 1.4e-6 (MobileNetV3-Small), all at float rounding level.
- Per-layer sparsity ranges from 44–59% (ResNet-8), 44–73% (ResNet-18) and 33–89% (MobileNetV3-Small).

### Reading the results

- **ResNet-18 loses nothing.** It has far more parameters than CIFAR-10 needs, so ternary weights are
  enough. Its QAT validation accuracy was already 87.8% after the first epoch and reached 95.2%.
- **ResNet-8 loses 2.3 points.** With only 78k parameters, it has little spare capacity to absorb the
  coarser weights.
- **MobileNetV3-Small loses 11.5 points and is unstable.** Its QAT validation accuracy fluctuated: the best
  was 75.8% (epoch 97), but the last epoch was 68.7%. Likely causes:
  - Depthwise convs have only 9 weights per channel (3x3), so per-channel ternarization is very coarse.
  - SE blocks produce multiplicative gates, so their errors scale the whole feature map.
  - Torchvision's BatchNorm for this model uses momentum 0.01, so the running statistics used at evaluation
    lag behind the changing ternary weights.

### Next steps for MobileNetV3-Small

- Run the planned ablations: depthwise FP32 vs ternary (`keep_depthwise_fp32`) and SE FP32 vs ternary
  (`keep_se_fp32`).
- Try recalibrating the BatchNorm running statistics on training data before evaluation, or a larger BN
  momentum during QAT.

The ResNet-8 ablations over `t ∈ {0.5, 0.6, 0.7, 0.8, 0.9}` and first/last layers FP32 vs ternary are also
planned. Their YAML configs are not written yet.
