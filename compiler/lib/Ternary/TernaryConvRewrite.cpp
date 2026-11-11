//===- TernaryConvRewrite.cpp - ternary conv -> shift-and-add (Strategy A) ===//
//
// Matches linalg.conv_2d_nchw_fchw whose filter is a readable constant with every
// element in {-1, 0, +1}, and replaces it with one linalg.generic per output channel:
//
//   out[n,f,h,w] = init[n,f,h,w] + sum_{(c,i,j) in P_f} in[n,c,s*h+i,s*w+j]
//                                - sum_{(c,i,j) in N_f} in[n,c,s*h+i,s*w+j]
//
// Taps are visited in the original (c, kh, kw) order, starting from the init, so the
// result is bit-identical to the dense conv (multiplication by +-1 / 0 is exact in IEEE).
// Each channel writes in place into its slice of one output tensor
// (extract_slice -> generic -> insert_slice), so bufferization adds no copies.
//
//===----------------------------------------------------------------------===//

#include "Ternary/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/ADT/DenseMap.h"

#include <vector>

namespace mlir::ternary {
#define GEN_PASS_DEF_TERNARYCONVREWRITE
#include "Ternary/Passes.h.inc"
} // namespace mlir::ternary

using namespace mlir;

namespace {

//===----------------------------------------------------------------------===//
// Stage 2: match
//===----------------------------------------------------------------------===//

/// Everything the rewrite needs about one ternary conv.
struct TernaryFilter {
  std::vector<float> w; // filter values, row-major [F][C][KH][KW]
  int64_t F, C, KH, KW; // filter shape
  int64_t strideH, strideW;
  int64_t nnz = 0; // number of nonzero taps over all channels
};

/// Read a constant f32 tensor from a dense_resource blob or an inline dense attr.
/// Fails if the data is not available (e.g. an elided resource).
static FailureOr<std::vector<float>> readF32(Attribute attr) {
  if (auto res = dyn_cast<DenseF32ResourceElementsAttr>(attr)) {
    std::optional<ArrayRef<float>> vals = res.tryGetAsArrayRef();
    if (!vals)
      return failure();
    return std::vector<float>(vals->begin(), vals->end());
  }
  if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
    if (!dense.getElementType().isF32())
      return failure();
    auto vals = dense.getValues<float>();
    return std::vector<float>(vals.begin(), vals.end());
  }
  return failure();
}

/// Decide whether `conv` can be rewritten; if so, return its filter data.
///   1. filter is a constant   2. its data is readable   3. every value is -1, +-0 or +1
///   4. static f32 shapes      5. dilation == 1 (any stride)
static FailureOr<TernaryFilter> matchTernary(linalg::Conv2DNchwFchwOp conv,
                                             bool requireTernary = true) {
  Value input = conv.getInputs()[0];
  Value filter = conv.getInputs()[1];
  Value init = conv.getOutputs()[0];

  for (Value v : {input, filter, init}) { // cond 4
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (!t || !t.hasStaticShape() || !t.getElementType().isF32())
      return failure();
  }
  if (!llvm::all_of(conv.getDilations().getValues<int64_t>(), // cond 5
                    [](int64_t d) { return d == 1; }))
    return failure();

  Attribute attr; // cond 1
  if (!matchPattern(filter, m_Constant(&attr)))
    return failure();
  FailureOr<std::vector<float>> vals = readF32(attr); // cond 2
  if (failed(vals))
    return failure();

  int64_t nnz = 0;
  for (float x : *vals) {
    if (x == 0.0f)
      continue;
    if (requireTernary && x != 1.0f && x != -1.0f)
      return failure();
    ++nnz;
  }

  auto fshape = cast<RankedTensorType>(filter.getType()).getShape();
  auto strides = llvm::to_vector(conv.getStrides().getValues<int64_t>());

  TernaryFilter tf;
  tf.w = std::move(*vals);
  tf.F = fshape[0];
  tf.C = fshape[1];
  tf.KH = fshape[2];
  tf.KW = fshape[3];
  tf.strideH = strides[0];
  tf.strideW = strides[1];
  tf.nnz = nnz;
  return tf;
}

//===----------------------------------------------------------------------===//
// Stage 3: taps
//===----------------------------------------------------------------------===//

/// One nonzero filter element of an output channel.
struct Tap {
  int64_t c, i, j;
  float w;         // the filter value (used in dense mode)
  bool positive;   // +1 -> add, -1 -> subtract (used in ternary mode)
};

static std::vector<std::vector<Tap>> extractTaps(const TernaryFilter &tf, bool skipZeros) {
  std::vector<std::vector<Tap>> taps(tf.F);
  for (int64_t f = 0; f < tf.F; ++f)
    for (int64_t c = 0; c < tf.C; ++c)
      for (int64_t i = 0; i < tf.KH; ++i)
        for (int64_t j = 0; j < tf.KW; ++j) {
          float w = tf.w[((f * tf.C + c) * tf.KH + i) * tf.KW + j];
          if (skipZeros && w == 0.0f)
            continue;
          taps[f].push_back({c, i, j, w, w > 0.0f});
        }
  return taps;
}

//===----------------------------------------------------------------------===//
// Stages 4-7: rewrite
//===----------------------------------------------------------------------===//

struct TernaryConvRewrite : public OpRewritePattern<linalg::Conv2DNchwFchwOp> {
  TernaryConvRewrite(MLIRContext *ctx, bool skipZeros)
    : OpRewritePattern(ctx), skipZeros(skipZeros) {}
  bool skipZeros;

  LogicalResult matchAndRewrite(linalg::Conv2DNchwFchwOp conv,
                                PatternRewriter &rewriter) const override {
    FailureOr<TernaryFilter> tf = matchTernary(conv, /*requireTernary=*/skipZeros);
    if (failed(tf))
      return rewriter.notifyMatchFailure(conv,
                                         "filter is not a readable ternary constant");

    std::vector<std::vector<Tap>> taps = extractTaps(*tf, skipZeros);

    Location loc = conv.getLoc();
    Value input = conv.getInputs()[0]; // padded input [N,C,Hp,Wp]
    Value init = conv.getOutputs()[0]; // accumulator init [N,F,OH,OW]
    auto outType = cast<RankedTensorType>(conv.getResultTypes()[0]);
    int64_t N = outType.getDimSize(0);
    int64_t OH = outType.getDimSize(2);
    int64_t OW = outType.getDimSize(3);
    Type f32 = outType.getElementType();
    auto chanType = RankedTensorType::get({N, OH, OW}, f32); // rank-reduced [N,1,OH,OW]

    auto idx = [&](int64_t v) -> OpFoldResult { return rewriter.getIndexAttr(v); };
    SmallVector<OpFoldResult> sizes = {idx(N), idx(1), idx(OH), idx(OW)};
    SmallVector<OpFoldResult> unitStrides = {idx(1), idx(1), idx(1), idx(1)};
    SmallVector<OpFoldResult> convStrides = {idx(1), idx(1), idx(tf->strideH),
                                             idx(tf->strideW)};

    // One strided window view of the input per distinct tap position (c, i, j):
    //   view[n,h,w] = input[n, c, s*h + i, s*w + j]   (becomes a memref.subview: no copy)
    llvm::DenseMap<int64_t, Value> tapView;
    auto viewOf = [&](const Tap &t) -> Value {
      int64_t key = (t.c * tf->KH + t.i) * tf->KW + t.j;
      auto it = tapView.find(key);
      if (it != tapView.end())
        return it->second;
      SmallVector<OpFoldResult> off = {idx(0), idx(t.c), idx(t.i), idx(t.j)};
      Value v = rewriter.create<tensor::ExtractSliceOp>(loc, chanType, input, off, sizes,
                                                        convStrides);
      tapView[key] = v;
      return v;
    };

    // Every operand of the per-channel generic now has the output's shape: identity maps.
    SmallVector<utils::IteratorType> iters(3, utils::IteratorType::parallel);
    AffineMap id = rewriter.getMultiDimIdentityMap(3);

    Value dest = rewriter.create<tensor::EmptyOp>(loc, outType.getShape(), f32);

    for (int64_t f = 0; f < tf->F; ++f) {
      SmallVector<OpFoldResult> offsets = {idx(0), idx(f), idx(0), idx(0)};

      Value initF = rewriter.create<tensor::ExtractSliceOp>(loc, chanType, init, offsets,
                                                            sizes, unitStrides);
      SmallVector<Value> ins = {initF};
      for (const Tap &t : taps[f])
        ins.push_back(viewOf(t));
      SmallVector<AffineMap> maps(ins.size() + 1, id); // all inputs + the output

      Value slice = rewriter.create<tensor::ExtractSliceOp>(loc, chanType, dest, offsets,
                                                            sizes, unitStrides);

      const std::vector<Tap> &tapsF = taps[f];
      Value chan =
          rewriter
              .create<linalg::GenericOp>(
                  loc, TypeRange{chanType}, ins, ValueRange{slice}, maps, iters,
                  [&](OpBuilder &b, Location l, ValueRange args) {
                    // args[0] = init, args[1..T] = tap values (in (c,i,j) order), last = out
                    Value acc = args[0];
                    for (size_t t = 0; t < tapsF.size(); ++t) {
                      Value x = args[1 + t];
                      if (skipZeros) {                                     // Strategy A
                        acc = tapsF[t].positive
                                  ? b.create<arith::AddFOp>(l, acc, x).getResult()
                                  : b.create<arith::SubFOp>(l, acc, x).getResult();
                      } else {                                             // A-dense: acc + x*w
                        Value w = b.create<arith::ConstantOp>(l, b.getF32FloatAttr(tapsF[t].w));
                        Value p = b.create<arith::MulFOp>(l, x, w);
                        acc = b.create<arith::AddFOp>(l, acc, p);
                      }
                    }
                    b.create<linalg::YieldOp>(l, acc);
                  })
              .getResult(0);

      dest = rewriter.create<tensor::InsertSliceOp>(loc, chan, dest, offsets, sizes,
                                                    unitStrides);
    }

    rewriter.replaceOp(conv, dest);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct TernaryConvRewritePass
    : public ternary::impl::TernaryConvRewriteBase<TernaryConvRewritePass> {
  using TernaryConvRewriteBase::TernaryConvRewriteBase; // inherit option-taking ctors

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    if (report) { // --ternary-conv-rewrite=report=true
      int idx = 0, matched = 0;
      func.walk([&](linalg::Conv2DNchwFchwOp conv) {
        FailureOr<TernaryFilter> tf = matchTernary(conv, /*requireTernary=*/skipZeros);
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

    RewritePatternSet patterns(&getContext());
    patterns.add<TernaryConvRewrite>(&getContext(), skipZeros);
    if (failed(applyPatternsGreedily(func, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace