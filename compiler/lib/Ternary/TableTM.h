//===- TableTM.h - strategy B2: tap-major table ("A's schedule, B's data") -===//
//
//   for f in [0, F):                            scf.for, out tensor as iter_arg
//     for k in [ptr[f], ptr[f+1]):              scf.for, out tensor as iter_arg
//       decode tap[k] -> c, kh, kw, sign        once per tap, not per pixel
//       for n, h:                               one output row at a time, explicit vectors:
//         acc_row = out[n, f, h, :]             vector.transfer_read  (vector<OW>)
//         x_row   = in[n, c, kh + s*h, kw::s]   transfer_read of s*OW contiguous lanes
//                                               (+ vector.shuffle picking every s-th lane)
//         out[n, f, h, :] = acc_row + (+/-) x_row   vector.transfer_write (in place)
//     out[:, f] = epilogue(out[:, f], f)        only with fuse-epilogue
//
// Each output still sums its taps in table order (= original reduction order), so results are
// bit-identical to strategies A/B and the stock conv. IR size is O(1) per conv plus the table.
//
// Sign: x's sign bit is flipped with a per-tap xor mask (acc + (-x) is bit-identical to
// acc - x, and is what the stock conv computes for w = -1). A tensor-level scf.if is
// deliberately NOT used: its results are only non-definite aliases for one-shot
// bufferization, so the tap loop would copy the accumulator on every iteration.
// Vectors are explicit because LLVM cannot prove the input and accumulator buffers disjoint,
// so it leaves an elementwise read-modify-write loop scalar.
// Lowering needs convert-vector-to-llvm (benchmark/compile.py runs it).
//
//===----------------------------------------------------------------------===//

#ifndef TERNARY_TABLETM_H
#define TERNARY_TABLETM_H

#include "EpilogueFusion.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"

#include <cstdint>
#include <vector>

namespace mlir::ternary {

/// One nonzero tap: input channel, kernel row/col, sign.
struct TableTap {
  int64_t c, kh, kw;
  bool positive;
};

/// Tap word layout (one i32 per tap): bit 31 = subtract, bits 10..30 = c, 5..9 = kh, 0..4 = kw.
bool tableTMFits(int64_t inChannels, int64_t KH, int64_t KW);

/// Emit the tap-major loop nest; returns the conv result (same type as `outType`).
/// `taps[f]` are output channel f's nonzero taps in reduction order. `input` is the (already
/// padded) NCHW input, `init` the conv's init tensor. `epi` may be null.
Value emitTableTM(OpBuilder &b, Location loc, Value input, Value init, RankedTensorType outType,
                  int64_t strideH, int64_t strideW,
                  llvm::ArrayRef<std::vector<TableTap>> taps, const Epilogue *epi);

} // namespace mlir::ternary

#endif // TERNARY_TABLETM_H
