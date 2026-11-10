#include "Ternary/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <vector>

namespace mlir::ternary {
#define GEN_PASS_DEF_TERNARYCONVREWRITE
#include "Ternary/Passes.h.inc"
} // namespace mlir::ternary

using namespace mlir;

namespace {

struct TernaryFilter {
  std::vector<float> w;        // row-major [F][C][KH][KW]
  int64_t F, C, KH, KW;
  int64_t strideH, strideW;
  int64_t nnz = 0;
};

static FailureOr<std::vector<float>> readF32(Attribute attr) {
  if (auto res = dyn_cast<DenseF32ResourceElementsAttr>(attr)) {
    std::optional<ArrayRef<float>> vals = res.tryGetAsArrayRef();
    if (!vals) return failure();
    return std::vector<float>(vals->begin(), vals->end());
  }
  if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
    if (!dense.getElementType().isF32()) return failure();
    auto vals = dense.getValues<float>();
    return std::vector<float>(vals.begin(), vals.end());
  }
  return failure();
}

static FailureOr<TernaryFilter> matchTernary(linalg::Conv2DNchwFchwOp conv) {
  Value input = conv.getInputs()[0];
  Value filter = conv.getInputs()[1];
  Value init = conv.getOutputs()[0];

  for (Value v : {input, filter, init}) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (!t || !t.hasStaticShape() || !t.getElementType().isF32()) return failure();
  }
  if (!llvm::all_of(conv.getDilations().getValues<int64_t>(),
                    [](int64_t d) { return d == 1; }))
    return failure();

  Attribute attr;
  if (!matchPattern(filter, m_Constant(&attr))) return failure();
  FailureOr<std::vector<float>> vals = readF32(attr);
  if (failed(vals)) return failure();

  int64_t nnz = 0;
  for (float x : *vals) {
    if (x == 0.0f) continue;
    if (x != 1.0f && x != -1.0f) return failure();
    ++nnz;
  }

  auto fshape = cast<RankedTensorType>(filter.getType()).getShape();
  auto strides = llvm::to_vector(conv.getStrides().getValues<int64_t>());

  TernaryFilter tf;
  tf.w = std::move(*vals);
  tf.F = fshape[0]; tf.C = fshape[1]; tf.KH = fshape[2]; tf.KW = fshape[3];
  tf.strideH = strides[0]; tf.strideW = strides[1];
  tf.nnz = nnz;
  return tf;
}

struct TernaryConvRewritePass
    : public ternary::impl::TernaryConvRewriteBase<TernaryConvRewritePass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();
    int idx = 0, matched = 0;
    func.walk([&](linalg::Conv2DNchwFchwOp conv) {
      FailureOr<TernaryFilter> tf = matchTernary(conv);
      llvm::errs() << "[ternary] conv #" << idx++ << ": ";
      if (failed(tf)) {
        llvm::errs() << "not ternary (left dense)\n";
        return;
      }
      ++matched;
      int64_t total = tf->F * tf->C * tf->KH * tf->KW;
      llvm::errs() << "F=" << tf->F << " C=" << tf->C << " K=" << tf->KH << "x" << tf->KW
                   << " stride=" << tf->strideH << " nnz=" << tf->nnz << "/" << total
                   << " (" << llvm::format("%.1f", 100.0 * (total - tf->nnz) / total)
                   << "% zero)\n";
    });
    llvm::errs() << "[ternary] " << matched << " of " << idx << " convs match\n";
  }
};

} // namespace