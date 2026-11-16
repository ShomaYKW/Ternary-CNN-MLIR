//===- TernaryConvRewrite.cpp - constant conv -> shift-and-add ------------===//
//
// Anchors: linalg.conv_2d_nchw_fchw (filter [F,C,KH,KW]) and
//          linalg.depthwise_conv_2d_nchw_chw (filter [C,KH,KW]; out channel f reads in channel f).
//
// Ternary filters:
//   strategy=unrolled (A): one elementwise generic per output channel, taps as strided views,
//                          out = init + sum_P view - sum_N view
//   strategy=table    (B): one generic per conv over (n,f,h,w); body loops over the channel's
//                          taps from int32 tables (CSR) and gathers from the flattened input
//   strategy=table-tm (B2): tap-major table (TableTM.cpp): per channel, a runtime loop over its
//                          taps; each tap adds one strided input slice to the whole channel
// Non-ternary constant filters: dense restructure (acc + x*w) if restructure-dense, else stock.
// All variants sum taps from the init in the original reduction order -> bit-identical results.
// fuse-epilogue: the per-channel scale/bias (+ ReLU) chain after the conv is emitted inside the
// same body (EpilogueFusion.cpp), and the fused op replaces the chain's last op.
//
//===----------------------------------------------------------------------===//

#include "Ternary/Passes.h"
#include "EpilogueFusion.h"
#include "TableTM.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <climits>
#include <vector>

namespace mlir::ternary {
#define GEN_PASS_DEF_TERNARYCONVREWRITE
#include "Ternary/Passes.h.inc"
} // namespace mlir::ternary

using namespace mlir;

namespace {

//===----------------------------------------------------------------------===//
// Match
//===----------------------------------------------------------------------===//

/// Filter data of one constant conv; w is row-major [F][C][KH][KW] (depthwise: C = 1).
struct ConstConv {
  std::vector<float> w;
  int64_t F, C, KH, KW;
  int64_t strideH, strideW;
  int64_t nnz = 0;
  int64_t inputElems = 0;                 // strategy B indexes the flattened input with int32
  int64_t inC = 0;                        // input channels (strategy B2 packs c into the tap word)
  bool ternary = true;
  bool depthwise = false;
};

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

/// Reshapes keep row-major element order, so the constant behind them is still the filter.
static Value lookThroughReshapes(Value v) {
  while (true) {
    if (auto c = v.getDefiningOp<tensor::CollapseShapeOp>()) { v = c.getSrc(); continue; }
    if (auto e = v.getDefiningOp<tensor::ExpandShapeOp>()) { v = e.getSrc(); continue; }
    return v;
  }
}

template <typename ConvOp>
static FailureOr<ConstConv> matchConv(ConvOp conv, bool depthwise) {
  Value input = conv.getInputs()[0];
  Value filter = conv.getInputs()[1];
  Value init = conv.getOutputs()[0];

  for (Value v : {input, filter, init}) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (!t || !t.hasStaticShape() || !t.getElementType().isF32())
      return failure();
  }
  if (!llvm::all_of(conv.getDilations().template getValues<int64_t>(),
                    [](int64_t d) { return d == 1; }))
    return failure();

  Attribute attr;
  if (!matchPattern(lookThroughReshapes(filter), m_Constant(&attr)))
    return failure();
  FailureOr<std::vector<float>> vals = readF32(attr);
  if (failed(vals))
    return failure();

  ConstConv cc;
  cc.depthwise = depthwise;
  auto fs = cast<RankedTensorType>(filter.getType()).getShape();
  if (depthwise) { cc.F = fs[0]; cc.C = 1;     cc.KH = fs[1]; cc.KW = fs[2]; }
  else           { cc.F = fs[0]; cc.C = fs[1]; cc.KH = fs[2]; cc.KW = fs[3]; }
  if (static_cast<int64_t>(vals->size()) != cc.F * cc.C * cc.KH * cc.KW)
    return failure();

  for (float x : *vals) {
    if (x == 0.0f)
      continue;                         // +0.0 and -0.0
    ++cc.nnz;
    if (x != 1.0f && x != -1.0f)
      cc.ternary = false;
  }

  auto strides = llvm::to_vector(conv.getStrides().template getValues<int64_t>());
  cc.strideH = strides[0];
  cc.strideW = strides[1];
  cc.inputElems = cast<RankedTensorType>(input.getType()).getNumElements();
  cc.inC = cast<RankedTensorType>(input.getType()).getDimSize(1);
  cc.w = std::move(*vals);
  return cc;
}

//===----------------------------------------------------------------------===//
// Decide
//===----------------------------------------------------------------------===//

enum class Emit { None, AddSub, Dense };

enum class Strategy { Unrolled, Table, TableTM };

static bool tableFits(const ConstConv &cc) { return cc.inputElems <= INT32_MAX; }

/// Can this ternary conv be encoded in the strategy's int32 tables? (Unrolled has none.)
static bool strategyFits(const ConstConv &cc, Strategy s) {
  if (s == Strategy::Table)
    return tableFits(cc);
  if (s == Strategy::TableTM)
    return ternary::tableTMFits(cc.inC, cc.KH, cc.KW);
  return true;
}

/// Single source of truth for what a conv becomes; the report and the rewrite both call it.
static Emit decide(const ConstConv &cc, bool skipZeros, bool restructureDense, Strategy s) {
  if (!skipZeros)
    return Emit::Dense;
  if (cc.ternary)
    return strategyFits(cc, s) ? Emit::AddSub : Emit::None;
  return restructureDense ? Emit::Dense : Emit::None;
}

static const char *noneReason(const ConstConv &cc) {
  return cc.ternary ? "conv does not fit the int32 tap tables" : "non-ternary filter, restructure-dense off";
}

static const char *emitName(Emit e, Strategy s) {
  if (e == Emit::AddSub)
    return s == Strategy::Table     ? "table (B)"
           : s == Strategy::TableTM ? "table tap-major (B2)"
                                    : "add/sub unrolled (A)";
  if (e == Emit::Dense)
    return "dense x*w";
  return "left stock";
}

//===----------------------------------------------------------------------===//
// Taps
//===----------------------------------------------------------------------===//

struct Tap {
  int64_t c, i, j;   // c = INPUT channel to read (= f for depthwise)
  float w;
  bool positive;
};

static std::vector<std::vector<Tap>> extractTaps(const ConstConv &cc, bool skipZeros) {
  std::vector<std::vector<Tap>> taps(cc.F);
  for (int64_t f = 0; f < cc.F; ++f)
    for (int64_t c = 0; c < cc.C; ++c)
      for (int64_t i = 0; i < cc.KH; ++i)
        for (int64_t j = 0; j < cc.KW; ++j) {
          float w = cc.w[((f * cc.C + c) * cc.KH + i) * cc.KW + j];
          if (skipZeros && w == 0.0f)
            continue;
          int64_t inC = cc.depthwise ? f : c;
          taps[f].push_back({inC, i, j, w, w > 0.0f});
        }
  return taps;
}

//===----------------------------------------------------------------------===//
// Strategy A (and dense restructure): one elementwise generic per output channel
//===----------------------------------------------------------------------===//

static Value emitShiftAdd(PatternRewriter &rewriter, Location loc, Value input, Value init,
                          RankedTensorType outType, const ConstConv &cc,
                          const std::vector<std::vector<Tap>> &taps, bool addSub, bool chain,
                          const ternary::Epilogue *epi) {
  int64_t N = outType.getDimSize(0);
  int64_t OH = outType.getDimSize(2);
  int64_t OW = outType.getDimSize(3);
  Type f32 = outType.getElementType();
  auto chanType = RankedTensorType::get({N, OH, OW}, f32);
  auto chan4Type = RankedTensorType::get({N, 1, OH, OW}, f32);

  auto idx = [&](int64_t v) -> OpFoldResult { return rewriter.getIndexAttr(v); };
  SmallVector<OpFoldResult> sizes = {idx(N), idx(1), idx(OH), idx(OW)};
  SmallVector<OpFoldResult> unitStrides = {idx(1), idx(1), idx(1), idx(1)};
  SmallVector<OpFoldResult> convStrides = {idx(1), idx(1), idx(cc.strideH), idx(cc.strideW)};

  llvm::DenseMap<int64_t, Value> tapView;
  auto viewOf = [&](const Tap &t) -> Value {
    int64_t key = (t.c * cc.KH + t.i) * cc.KW + t.j;
    auto it = tapView.find(key);
    if (it != tapView.end())
      return it->second;
    SmallVector<OpFoldResult> off = {idx(0), idx(t.c), idx(t.i), idx(t.j)};
    Value v = rewriter.create<tensor::ExtractSliceOp>(loc, chanType, input, off, sizes,
                                                      convStrides);
    tapView[key] = v;
    return v;
  };

  SmallVector<utils::IteratorType> iters(3, utils::IteratorType::parallel);
  AffineMap id = rewriter.getMultiDimIdentityMap(3);
  SmallVector<ReassociationIndices> toRank4 = {{0, 1}, {2}, {3}};

  Value dest;
  SmallVector<Value> chans;
  if (chain)
    dest = rewriter.create<tensor::EmptyOp>(loc, outType.getShape(), f32);

  for (int64_t f = 0; f < cc.F; ++f) {
    SmallVector<OpFoldResult> offsets = {idx(0), idx(f), idx(0), idx(0)};
    Value initF = rewriter.create<tensor::ExtractSliceOp>(loc, chanType, init, offsets, sizes,
                                                          unitStrides);
    SmallVector<Value> ins = {initF};
    for (const Tap &t : taps[f])
      ins.push_back(viewOf(t));
    SmallVector<AffineMap> maps(ins.size() + 1, id);

    Value outF = chain ? rewriter.create<tensor::ExtractSliceOp>(loc, chanType, dest, offsets,
                                                                 sizes, unitStrides).getResult()
                       : rewriter.create<tensor::EmptyOp>(loc, chanType.getShape(), f32)
                             .getResult();

    const std::vector<Tap> &tapsF = taps[f];
    Value chan =
        rewriter
            .create<linalg::GenericOp>(
                loc, TypeRange{chanType}, ins, ValueRange{outF}, maps, iters,
                [&](OpBuilder &b, Location l, ValueRange args) {
                  Value acc = args[0];
                  for (size_t t = 0; t < tapsF.size(); ++t) {
                    Value x = args[1 + t];
                    if (addSub) {
                      acc = tapsF[t].positive ? b.create<arith::AddFOp>(l, acc, x).getResult()
                                              : b.create<arith::SubFOp>(l, acc, x).getResult();
                    } else {
                      Value w = b.create<arith::ConstantOp>(l, b.getF32FloatAttr(tapsF[t].w));
                      Value p = b.create<arith::MulFOp>(l, x, w);
                      acc = b.create<arith::AddFOp>(l, acc, p);
                    }
                  }
                  if (epi)
                    acc = ternary::emitEpilogue(b, l, *epi, acc,
                                                b.create<arith::ConstantIndexOp>(l, f));
                  b.create<linalg::YieldOp>(l, acc);
                })
            .getResult(0);

    if (chain)
      dest = rewriter.create<tensor::InsertSliceOp>(loc, chan, dest, offsets, sizes, unitStrides);
    else
      chans.push_back(rewriter.create<tensor::ExpandShapeOp>(loc, chan4Type, chan, toRank4));
  }

  if (chain)
    return dest;
  return rewriter.create<tensor::ConcatOp>(loc, /*dim=*/1, chans);
}

//===----------------------------------------------------------------------===//
// Strategy B: one generic per conv, taps in int32 tables (CSR), gather loop
//===----------------------------------------------------------------------===//

/// out[n,f,h,w] = init + sum_{k in [ptr[f], ptr[f+1])} sign_k * in_flat[base + off_k]
/// base = n*C*Hp*Wp + s*h*Wp + s*w,  off_k = c*Hp*Wp + i*Wp + j.
/// Sign packed into offs: v = off (add) or -(off+1) (subtract); off = v ^ (v >> 31).
static FailureOr<Value> emitTable(PatternRewriter &rewriter, Location loc, Value input,
                                  Value init, RankedTensorType outType, const ConstConv &cc,
                                  const std::vector<std::vector<Tap>> &taps,
                                  const ternary::Epilogue *epi) {
  auto inType = cast<RankedTensorType>(input.getType());
  int64_t Cin = inType.getDimSize(1), Hp = inType.getDimSize(2), Wp = inType.getDimSize(3);
  int64_t chanStride = Hp * Wp;
  int64_t batchStride = Cin * Hp * Wp;
  if (!tableFits(cc))                     // decide() already excludes this; keep the guard
    return failure();

  std::vector<int32_t> offs;
  std::vector<int32_t> ptr = {0};
  for (int64_t f = 0; f < cc.F; ++f) {
    for (const Tap &t : taps[f]) {
      int64_t off = t.c * chanStride + t.i * Wp + t.j;
      offs.push_back(t.positive ? static_cast<int32_t>(off) : static_cast<int32_t>(-(off + 1)));
    }
    ptr.push_back(static_cast<int32_t>(offs.size()));
  }
  if (offs.empty())
    offs.push_back(0); // never read

  Type i32 = rewriter.getI32Type();
  Type f32 = outType.getElementType();
  auto offsType = RankedTensorType::get({static_cast<int64_t>(offs.size())}, i32);
  auto ptrType = RankedTensorType::get({static_cast<int64_t>(ptr.size())}, i32);
  Value offsT = rewriter.create<arith::ConstantOp>(
      loc, DenseIntElementsAttr::get(offsType, ArrayRef<int32_t>(offs)));
  Value ptrT = rewriter.create<arith::ConstantOp>(
      loc, DenseIntElementsAttr::get(ptrType, ArrayRef<int32_t>(ptr)));

  SmallVector<ReassociationIndices> all = {{0, 1, 2, 3}};
  Value inFlat = rewriter.create<tensor::CollapseShapeOp>(loc, input, all);

  Value empty = rewriter.create<tensor::EmptyOp>(loc, outType.getShape(), f32);
  AffineMap id4 = rewriter.getMultiDimIdentityMap(4);
  SmallVector<AffineMap> maps = {id4, id4};
  SmallVector<utils::IteratorType> iters(4, utils::IteratorType::parallel);
  int64_t sH = cc.strideH, sW = cc.strideW;

  Value out =
      rewriter
          .create<linalg::GenericOp>(
              loc, TypeRange{outType}, ValueRange{init}, ValueRange{empty}, maps, iters,
              [&](OpBuilder &b, Location l, ValueRange args) {
                auto cidx = [&](int64_t v) -> Value {
                  return b.create<arith::ConstantIndexOp>(l, v);
                };
                Value n = b.create<linalg::IndexOp>(l, 0);
                Value f = b.create<linalg::IndexOp>(l, 1);
                Value h = b.create<linalg::IndexOp>(l, 2);
                Value w = b.create<linalg::IndexOp>(l, 3);

                Value base = b.create<arith::AddIOp>(
                    l, b.create<arith::MulIOp>(l, n, cidx(batchStride)),
                    b.create<arith::AddIOp>(l, b.create<arith::MulIOp>(l, h, cidx(sH * Wp)),
                                            b.create<arith::MulIOp>(l, w, cidx(sW))));

                Value fp1 = b.create<arith::AddIOp>(l, f, cidx(1));
                Value lo = b.create<arith::IndexCastOp>(
                    l, b.getIndexType(), b.create<tensor::ExtractOp>(l, ptrT, ValueRange{f}));
                Value hi = b.create<arith::IndexCastOp>(
                    l, b.getIndexType(), b.create<tensor::ExtractOp>(l, ptrT, ValueRange{fp1}));

                Value c31 = b.create<arith::ConstantOp>(l, b.getI32IntegerAttr(31));
                Value c0 = b.create<arith::ConstantOp>(l, b.getI32IntegerAttr(0));

                auto loop = b.create<scf::ForOp>(
                    l, lo, hi, cidx(1), ValueRange{args[0]},
                    [&](OpBuilder &lb, Location ll, Value k, ValueRange iter) {
                      Value v = lb.create<tensor::ExtractOp>(ll, offsT, ValueRange{k});
                      Value sgnMask = lb.create<arith::ShRSIOp>(ll, v, c31);
                      Value off = lb.create<arith::XOrIOp>(ll, v, sgnMask);
                      Value neg =
                          lb.create<arith::CmpIOp>(ll, arith::CmpIPredicate::slt, v, c0);
                      Value pos = lb.create<arith::AddIOp>(
                          ll, base, lb.create<arith::IndexCastOp>(ll, lb.getIndexType(), off));
                      Value x = lb.create<tensor::ExtractOp>(ll, inFlat, ValueRange{pos});
                      Value acc = iter[0];
                      Value addv = lb.create<arith::AddFOp>(ll, acc, x);
                      Value subv = lb.create<arith::SubFOp>(ll, acc, x);
                      Value r = lb.create<arith::SelectOp>(ll, neg, subv, addv);
                      lb.create<scf::YieldOp>(ll, ValueRange{r});
                    });
                Value r = loop.getResult(0);
                if (epi)
                  r = ternary::emitEpilogue(b, l, *epi, r, f);
                b.create<linalg::YieldOp>(l, r);
              })
          .getResult(0);
  return out;
}

//===----------------------------------------------------------------------===//
// Patterns: one per anchor op, same helpers
//===----------------------------------------------------------------------===//

template <typename ConvOp, bool Depthwise>
struct ConvRewrite : public OpRewritePattern<ConvOp> {
  ConvRewrite(MLIRContext *ctx, bool skipZeros, bool restructureDense, bool chainSlices,
              Strategy strategy, bool fuseEpilogue)
      : OpRewritePattern<ConvOp>(ctx), skipZeros(skipZeros),
        restructureDense(restructureDense), chainSlices(chainSlices), strategy(strategy),
        fuseEpilogue(fuseEpilogue) {}
  bool skipZeros, restructureDense, chainSlices;
  Strategy strategy;
  bool fuseEpilogue;

  LogicalResult matchAndRewrite(ConvOp conv, PatternRewriter &rewriter) const override {
    FailureOr<ConstConv> cc = matchConv(conv, Depthwise);
    if (failed(cc))
      return rewriter.notifyMatchFailure(conv, "filter is not a readable f32 constant");
    Emit e = decide(*cc, skipZeros, restructureDense, strategy);
    if (e == Emit::None)
      return rewriter.notifyMatchFailure(conv, noneReason(*cc));

    bool addSub = (e == Emit::AddSub);
    std::vector<std::vector<Tap>> taps = extractTaps(*cc, /*skipZeros=*/addSub);
    auto outType = cast<RankedTensorType>(conv.getResultTypes()[0]);
    Value input = conv.getInputs()[0];
    Value init = conv.getOutputs()[0];

    // Fusion: emit at the chain's last op (its per-channel operands may be defined after the conv).
    ternary::Epilogue epi;
    if (fuseEpilogue)
      epi = ternary::matchEpilogue(conv->getResult(0));
    const ternary::Epilogue *ep = epi.empty() ? nullptr : &epi;
    OpBuilder::InsertionGuard guard(rewriter);
    if (ep)
      rewriter.setInsertionPoint(epi.last);

    Value out;
    if (addSub && strategy == Strategy::TableTM) {
      std::vector<std::vector<ternary::TableTap>> tm(taps.size());
      for (size_t f = 0; f < taps.size(); ++f)
        for (const Tap &t : taps[f])
          tm[f].push_back({t.c, t.i, t.j, t.positive});
      out = ternary::emitTableTM(rewriter, conv.getLoc(), input, init, outType, cc->strideH,
                                 cc->strideW, tm, ep);
    } else if (addSub && strategy == Strategy::Table) {
      FailureOr<Value> b = emitTable(rewriter, conv.getLoc(), input, init, outType, *cc, taps, ep);
      if (failed(b))
        return rewriter.notifyMatchFailure(conv, "input too large for int32 offsets");
      out = *b;
    } else {
      out = emitShiftAdd(rewriter, conv.getLoc(), input, init, outType, *cc, taps, addSub,
                         chainSlices, ep);
    }
    if (!ep) {
      rewriter.replaceOp(conv, out);
      return success();
    }
    SmallVector<Operation *> chain;               // conv's single-use chain, up to epi.last
    for (Operation *op = *conv->getResult(0).getUsers().begin();;
         op = *op->getResult(0).getUsers().begin()) {
      chain.push_back(op);
      if (op == epi.last)
        break;
    }
    rewriter.replaceOp(epi.last, out);
    for (auto it = std::next(chain.rbegin()); it != chain.rend(); ++it)
      rewriter.eraseOp(*it);
    rewriter.eraseOp(conv);
    return success();
  }
};

using FchwRewrite = ConvRewrite<linalg::Conv2DNchwFchwOp, /*Depthwise=*/false>;
using DepthwiseRewrite = ConvRewrite<linalg::DepthwiseConv2DNchwChwOp, /*Depthwise=*/true>;

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct TernaryConvRewritePass
    : public ternary::impl::TernaryConvRewriteBase<TernaryConvRewritePass> {
  using TernaryConvRewriteBase::TernaryConvRewriteBase;

  void reportOne(int idx, const char *kind, Operation *conv, FailureOr<ConstConv> cc,
                 Strategy s) {
    llvm::errs() << "[ternary] #" << idx << " " << kind << ": ";
    if (failed(cc)) {
      llvm::errs() << "not a constant filter (left stock)\n";
      return;
    }
    int64_t total = cc->F * cc->C * cc->KH * cc->KW;
    Emit e = decide(*cc, skipZeros, restructureDense, s);
    llvm::errs() << "F=" << cc->F << " C=" << cc->C << " K=" << cc->KH << "x" << cc->KW
                 << " s=" << cc->strideH << " " << (cc->ternary ? "ternary" : "non-ternary")
                 << " nnz=" << cc->nnz << "/" << total << " ("
                 << llvm::format("%.1f", 100.0 * (total - cc->nnz) / total) << "% zero) -> "
                 << emitName(e, s);
    if (e == Emit::None)
      llvm::errs() << " (" << noneReason(*cc) << ")";
    if (e != Emit::None && fuseEpilogue) {
      ternary::Epilogue epi = ternary::matchEpilogue(conv->getResult(0));
      llvm::errs() << " +epilogue(" << epi.steps.size() << " ops" << (epi.relu ? ", relu" : "")
                   << ")";
    }
    llvm::errs() << "\n";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();

    Strategy s;
    if (strategy == "unrolled")
      s = Strategy::Unrolled;
    else if (strategy == "table")
      s = Strategy::Table;
    else if (strategy == "table-tm")
      s = Strategy::TableTM;
    else {
      func.emitError() << "ternary-conv-rewrite: unknown strategy '" << strategy << "'";
      return signalPassFailure();
    }

    if (report) {
      int idx = 0;
      func.walk([&](Operation *op) {
        if (auto c = dyn_cast<linalg::Conv2DNchwFchwOp>(op))
          reportOne(idx++, "conv", c, matchConv(c, false), s);
        else if (auto d = dyn_cast<linalg::DepthwiseConv2DNchwChwOp>(op))
          reportOne(idx++, "depthwise", d, matchConv(d, true), s);
      });
    }

    RewritePatternSet patterns(&getContext());
    patterns.add<FchwRewrite, DepthwiseRewrite>(&getContext(), skipZeros, restructureDense,
                                                chainSlices, s, fuseEpilogue);
    if (failed(applyPatternsGreedily(func, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace