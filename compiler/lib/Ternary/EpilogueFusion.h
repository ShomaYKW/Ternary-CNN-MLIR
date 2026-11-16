//===- EpilogueFusion.h - conv epilogue (scale/bias + ReLU) fusion helper -===//
//
// Matches the elementwise chain that follows a conv in the imported IR,
//   %m = generic(%conv, s) { mulf }     per-channel operand, map (d0,d1,0,0) / (d1,0,0) / (d1)
//   %b = generic(%m, b)    { addf }     (any number of per-channel mulf/addf/subf steps)
//   %r = generic(%b)       { cmpf ugt %x, 0 ; select }   optional ReLU, ends the chain
// and re-emits it per element inside the rewritten conv body, with the same ops in the
// same order and the same operand order (so results stay bit-identical).
//
//===----------------------------------------------------------------------===//

#ifndef TERNARY_EPILOGUEFUSION_H
#define TERNARY_EPILOGUEFUSION_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::ternary {

/// One per-channel step: acc = acc <op> c[f]  (or c[f] <op> acc when !accIsLhs).
struct EpilogueStep {
  enum class Kind { Mul, Add, Sub };
  Kind kind;
  Value perChannel;      // tensor holding one value per output channel (others dims are 1)
  unsigned channelDim;   // which dim of perChannel indexes the output channel
  bool accIsLhs;         // operand order of the original op (matters for subf)
};

struct Epilogue {
  llvm::SmallVector<EpilogueStep, 4> steps;
  bool relu = false;
  Operation *last = nullptr;   // op whose result the fused conv replaces; null = nothing matched

  bool empty() const { return last == nullptr; }
};

/// Match the epilogue chain that consumes `convResult` (rank-4 NCHW f32). Each op in the chain
/// must be the only user of the previous value. Returns an empty Epilogue if nothing matches.
Epilogue matchEpilogue(Value convResult);

/// Emit the epilogue on scalar `acc` for output channel `channel` (an index value, e.g. a
/// constant in strategy A or linalg.index 1 in strategy B). Call inside the conv body, before
/// the yield. The caller must insert the fused op at/after `epi.last` so every per-channel
/// operand dominates it.
Value emitEpilogue(OpBuilder &b, Location loc, const Epilogue &epi, Value acc, Value channel);

} // namespace mlir::ternary

#endif // TERNARY_EPILOGUEFUSION_H
