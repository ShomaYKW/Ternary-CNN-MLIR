//===- EpilogueFusion.cpp - conv epilogue (scale/bias + ReLU) fusion ------===//

#include "EpilogueFusion.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"

#include <optional>

using namespace mlir;
using namespace mlir::ternary;

namespace {

/// Elementwise generic over the conv's NCHW iteration space: all parallel, one init,
/// result type equal to `type`, identity output map.
static bool isElementwiseOn(linalg::GenericOp g, RankedTensorType type) {
  if (g.getNumDpsInits() != 1 || g->getNumResults() != 1 || g->getResult(0).getType() != type)
    return false;
  if (g.getNumParallelLoops() != g.getNumLoops())
    return false;
  SmallVector<AffineMap> maps = g.getIndexingMapsArray();
  return maps.back().isIdentity();
}

/// If `map` reads operand `t` once per output channel (results: d1 at one position; elsewhere
/// constant 0 or another loop dim on a size-1 operand dim, e.g. (d0,d1,0,0) on 1xFx1x1; that
/// dim has size F, every other dim size 1), return the channel position.
static std::optional<unsigned> perChannelDim(AffineMap map, RankedTensorType t, int64_t F) {
  if (map.getNumDims() != 4 || !t.hasStaticShape())
    return std::nullopt;
  std::optional<unsigned> pos;
  for (auto [i, e] : llvm::enumerate(map.getResults())) {
    if (auto d = dyn_cast<AffineDimExpr>(e)) {
      if (d.getPosition() == 1) {
        if (pos)
          return std::nullopt;
        pos = i;
      }                                   // other loop dims: operand dim must be size 1 (below)
    } else if (auto c = dyn_cast<AffineConstantExpr>(e)) {
      if (c.getValue() != 0)
        return std::nullopt;
    } else {
      return std::nullopt;
    }
  }
  if (!pos || t.getDimSize(*pos) != F)
    return std::nullopt;
  for (int64_t i = 0; i < t.getRank(); ++i)
    if (static_cast<unsigned>(i) != *pos && t.getDimSize(i) != 1)
      return std::nullopt;
  return pos;
}

/// Body is exactly `%r = <op> %a, %b ; linalg.yield %r`.
static Operation *singleOpBody(linalg::GenericOp g) {
  Block &body = g.getRegion().front();
  if (body.getOperations().size() != 2)
    return nullptr;
  Operation *op = &body.front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!yield || yield.getNumOperands() != 1 || yield.getOperand(0) != op->getResult(0))
    return nullptr;
  return op;
}

/// generic(%v, c) { %r = mulf/addf/subf ... } with c per-channel.
static std::optional<EpilogueStep> matchStep(linalg::GenericOp g, Value v, RankedTensorType type) {
  if (g.getNumDpsInputs() != 2 || !isElementwiseOn(g, type))
    return std::nullopt;
  Operation *op = singleOpBody(g);
  if (!op)
    return std::nullopt;

  EpilogueStep::Kind kind;
  if (isa<arith::MulFOp>(op))
    kind = EpilogueStep::Kind::Mul;
  else if (isa<arith::AddFOp>(op))
    kind = EpilogueStep::Kind::Add;
  else if (isa<arith::SubFOp>(op))
    kind = EpilogueStep::Kind::Sub;
  else
    return std::nullopt;

  unsigned vi = (g.getDpsInputs()[0] == v) ? 0 : 1;
  unsigned ci = 1 - vi;
  if (g.getDpsInputs()[vi] != v || g.getDpsInputs()[ci] == v)
    return std::nullopt;
  SmallVector<AffineMap> maps = g.getIndexingMapsArray();
  if (!maps[vi].isIdentity())
    return std::nullopt;

  Value c = g.getDpsInputs()[ci];
  auto ct = dyn_cast<RankedTensorType>(c.getType());
  if (!ct || ct.getElementType() != type.getElementType())
    return std::nullopt;
  std::optional<unsigned> dim = perChannelDim(maps[ci], ct, type.getDimSize(1));
  if (!dim)
    return std::nullopt;

  Block &body = g.getRegion().front();
  Value accArg = body.getArgument(vi), cArg = body.getArgument(ci);
  bool accIsLhs;
  if (op->getOperand(0) == accArg && op->getOperand(1) == cArg)
    accIsLhs = true;
  else if (op->getOperand(0) == cArg && op->getOperand(1) == accArg)
    accIsLhs = false;
  else
    return std::nullopt;

  return EpilogueStep{kind, c, *dim, accIsLhs};
}

/// generic(%v) { %p = cmpf ugt %x, 0.0 ; %r = select %p, %x, 0.0 ; yield %r }
static bool matchRelu(linalg::GenericOp g, Value v, RankedTensorType type) {
  if (g.getNumDpsInputs() != 1 || g.getDpsInputs()[0] != v || !isElementwiseOn(g, type))
    return false;
  if (!g.getIndexingMapsArray()[0].isIdentity())
    return false;
  Block &body = g.getRegion().front();
  if (body.getOperations().size() != 3)
    return false;
  auto cmp = dyn_cast<arith::CmpFOp>(&body.front());
  auto sel = dyn_cast_or_null<arith::SelectOp>(cmp ? cmp->getNextNode() : nullptr);
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!cmp || !sel || !yield || yield.getNumOperands() != 1 || yield.getOperand(0) != sel)
    return false;
  Value x = body.getArgument(0);
  return cmp.getPredicate() == arith::CmpFPredicate::UGT && cmp.getLhs() == x &&
         matchPattern(cmp.getRhs(), m_AnyZeroFloat()) && sel.getCondition() == cmp &&
         sel.getTrueValue() == x && sel.getFalseValue() == cmp.getRhs();
}

} // namespace

Epilogue mlir::ternary::matchEpilogue(Value convResult) {
  Epilogue epi;
  auto type = dyn_cast<RankedTensorType>(convResult.getType());
  if (!type || type.getRank() != 4 || !type.getElementType().isF32())
    return epi;

  Value v = convResult;
  while (v.hasOneUse()) {
    auto g = dyn_cast<linalg::GenericOp>(*v.getUsers().begin());
    if (!g)
      break;
    if (std::optional<EpilogueStep> step = matchStep(g, v, type)) {
      epi.steps.push_back(*step);
    } else if (matchRelu(g, v, type)) {
      epi.relu = true;
      epi.last = g;
      break;                              // ReLU ends the chain
    } else {
      break;
    }
    epi.last = g;
    v = g->getResult(0);
  }
  return epi;
}

Value mlir::ternary::emitEpilogue(OpBuilder &b, Location loc, const Epilogue &epi, Value acc,
                                  Value channel) {
  Value zeroIdx;
  for (const EpilogueStep &s : epi.steps) {
    auto ct = cast<RankedTensorType>(s.perChannel.getType());
    SmallVector<Value> idx;
    for (int64_t i = 0; i < ct.getRank(); ++i) {
      if (static_cast<unsigned>(i) == s.channelDim) {
        idx.push_back(channel);
      } else {
        if (!zeroIdx)
          zeroIdx = b.create<arith::ConstantIndexOp>(loc, 0);
        idx.push_back(zeroIdx);
      }
    }
    Value c = b.create<tensor::ExtractOp>(loc, s.perChannel, idx);
    Value lhs = s.accIsLhs ? acc : c;
    Value rhs = s.accIsLhs ? c : acc;
    switch (s.kind) {
    case EpilogueStep::Kind::Mul: acc = b.create<arith::MulFOp>(loc, lhs, rhs); break;
    case EpilogueStep::Kind::Add: acc = b.create<arith::AddFOp>(loc, lhs, rhs); break;
    case EpilogueStep::Kind::Sub: acc = b.create<arith::SubFOp>(loc, lhs, rhs); break;
    }
  }
  if (epi.relu) {
    Value zero = b.create<arith::ConstantOp>(loc, b.getFloatAttr(acc.getType(), 0.0));
    Value pos = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::UGT, acc, zero);
    acc = b.create<arith::SelectOp>(loc, pos, acc, zero);
  }
  return acc;
}
