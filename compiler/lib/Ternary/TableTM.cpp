//===- TableTM.cpp - strategy B2: tap-major table --------------------------===//

#include "TableTM.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"

using namespace mlir;
using namespace mlir::ternary;

namespace {
constexpr unsigned kKwBits = 5, kKhBits = 5, kCBits = 21;   // + 1 sign bit = 32
constexpr unsigned kKhShift = kKwBits, kCShift = kKwBits + kKhBits;
} // namespace

bool mlir::ternary::tableTMFits(int64_t inChannels, int64_t KH, int64_t KW) {
  return inChannels <= (int64_t(1) << kCBits) && KH <= (int64_t(1) << kKhBits) &&
         KW <= (int64_t(1) << kKwBits);
}

Value mlir::ternary::emitTableTM(OpBuilder &b, Location loc, Value input, Value init,
                                 RankedTensorType outType, int64_t strideH, int64_t strideW,
                                 llvm::ArrayRef<std::vector<TableTap>> taps,
                                 const Epilogue *epi) {
  int64_t N = outType.getDimSize(0), F = outType.getDimSize(1);
  int64_t OH = outType.getDimSize(2), OW = outType.getDimSize(3);
  Type f32 = outType.getElementType();
  Type i32 = b.getI32Type();
  auto chanType = RankedTensorType::get({N, OH, OW}, f32);
  auto rowF = VectorType::get({OW}, f32);
  auto rowI = VectorType::get({OW}, i32);
  auto wideF = VectorType::get({strideW * OW}, f32);   // == rowF when strideW == 1

  // Tables: packed tap words + CSR row pointers.
  std::vector<int32_t> words;
  std::vector<int32_t> ptr = {0};
  for (int64_t f = 0; f < F; ++f) {
    for (const TableTap &t : taps[f]) {
      uint32_t w = (static_cast<uint32_t>(t.c) << kCShift) |
                   (static_cast<uint32_t>(t.kh) << kKhShift) | static_cast<uint32_t>(t.kw);
      if (!t.positive)
        w |= 0x80000000u;
      words.push_back(static_cast<int32_t>(w));
    }
    ptr.push_back(static_cast<int32_t>(words.size()));
  }
  if (words.empty())
    words.push_back(0); // never read

  auto wordsType = RankedTensorType::get({static_cast<int64_t>(words.size())}, i32);
  auto ptrType = RankedTensorType::get({static_cast<int64_t>(ptr.size())}, i32);
  Value wordsT = b.create<arith::ConstantOp>(
      loc, DenseIntElementsAttr::get(wordsType, ArrayRef<int32_t>(words)));
  Value ptrT = b.create<arith::ConstantOp>(
      loc, DenseIntElementsAttr::get(ptrType, ArrayRef<int32_t>(ptr)));

  auto i32c = [&](int64_t v) -> Value {
    return b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(static_cast<int32_t>(v)));
  };
  auto ic = [&](int64_t v) -> Value { return b.create<arith::ConstantIndexOp>(loc, v); };
  Value c0 = ic(0), c1 = ic(1), cF = ic(F), cN = ic(N), cOH = ic(OH), cSH = ic(strideH);
  Value signBit = i32c(INT32_MIN);
  Value cShift = i32c(kCShift), khShift = i32c(kKhShift);
  Value cMask = i32c((int64_t(1) << kCBits) - 1);
  Value kMask = i32c((int64_t(1) << kKwBits) - 1);         // kKhBits == kKwBits
  Value padF = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(0.0f));

  // Stride-W pick: lanes 0, s, 2s, ... of the contiguous wide row.
  SmallVector<int64_t> pick;
  for (int64_t i = 0; i < OW; ++i)
    pick.push_back(i * strideW);
  // Wide row may run past the padded width by up to strideW-1 lanes (never picked): masked.
  SmallVector<bool> wideInBounds = {strideW == 1};
  SmallVector<bool> rowInBounds = {true};

  auto idx = [&](int64_t v) -> OpFoldResult { return b.getIndexAttr(v); };
  SmallVector<OpFoldResult> sizes = {idx(N), idx(1), idx(OH), idx(OW)};
  SmallVector<OpFoldResult> unitStrides(4, idx(1));
  AffineMap id3 = b.getMultiDimIdentityMap(3);
  SmallVector<utils::IteratorType> iters(3, utils::IteratorType::parallel);

  auto outer = b.create<scf::ForOp>(
      loc, c0, cF, c1, ValueRange{init},
      [&](OpBuilder &ob, Location l, Value f, ValueRange outIter) {
        Value fp1 = ob.create<arith::AddIOp>(l, f, c1);
        Value lo = ob.create<arith::IndexCastOp>(
            l, ob.getIndexType(), ob.create<tensor::ExtractOp>(l, ptrT, ValueRange{f}));
        Value hi = ob.create<arith::IndexCastOp>(
            l, ob.getIndexType(), ob.create<tensor::ExtractOp>(l, ptrT, ValueRange{fp1}));

        auto tapLoop = ob.create<scf::ForOp>(
            l, lo, hi, c1, ValueRange{outIter[0]},
            [&](OpBuilder &tb, Location tl, Value k, ValueRange tapIter) {
              // Decode once per tap.
              Value v = tb.create<tensor::ExtractOp>(tl, wordsT, ValueRange{k});
              Value mask = tb.create<arith::AndIOp>(tl, v, signBit);   // 0 or 0x80000000
              auto field = [&](Value shift, Value m) -> Value {
                Value x = shift ? tb.create<arith::ShRUIOp>(tl, v, shift).getResult() : v;
                x = tb.create<arith::AndIOp>(tl, x, m);
                return tb.create<arith::IndexCastOp>(tl, tb.getIndexType(), x);
              };
              Value c = field(cShift, cMask);
              Value kh = field(khShift, kMask);
              Value kw = field(Value(), kMask);
              Value maskV = tb.create<vector::BroadcastOp>(tl, rowI, mask);

              // Every output row of channel f: acc_row += (x_row with sign bit ^ mask).
              auto nLoop = tb.create<scf::ForOp>(
                  tl, c0, cN, c1, ValueRange{tapIter[0]},
                  [&](OpBuilder &nb, Location nl, Value n, ValueRange nIter) {
                    auto hLoop = nb.create<scf::ForOp>(
                        nl, c0, cOH, c1, ValueRange{nIter[0]},
                        [&](OpBuilder &rb, Location rl, Value h, ValueRange hIter) {
                          Value acc = hIter[0];
                          Value ih = rb.create<arith::AddIOp>(
                              rl, kh, rb.create<arith::MulIOp>(rl, h, cSH));
                          Value xw = rb.create<vector::TransferReadOp>(
                              rl, wideF, input, ValueRange{n, c, ih, kw}, padF,
                              ArrayRef<bool>(wideInBounds));
                          Value x = strideW == 1
                                        ? xw
                                        : rb.create<vector::ShuffleOp>(rl, rowF, xw, xw, pick)
                                              .getResult();
                          Value a = rb.create<vector::TransferReadOp>(
                              rl, rowF, acc, ValueRange{n, f, h, c0}, padF,
                              ArrayRef<bool>(rowInBounds));
                          Value xi = rb.create<arith::BitcastOp>(rl, rowI, x);
                          Value xs = rb.create<arith::BitcastOp>(
                              rl, rowF, rb.create<arith::XOrIOp>(rl, xi, maskV));
                          Value r = rb.create<arith::AddFOp>(rl, a, xs);
                          Value accNext =
                              rb.create<vector::TransferWriteOp>(rl, r, acc,
                                                                 ValueRange{n, f, h, c0},
                                                                 ArrayRef<bool>(rowInBounds))
                                  .getResult();
                          rb.create<scf::YieldOp>(rl, ValueRange{accNext});
                        });
                    nb.create<scf::YieldOp>(nl, hLoop.getResults());
                  });
              tb.create<scf::YieldOp>(tl, nLoop.getResults());
            });
        Value out = tapLoop.getResult(0);

        if (epi) {
          SmallVector<OpFoldResult> chanOff = {idx(0), f, idx(0), idx(0)};
          Value chan =
              ob.create<tensor::ExtractSliceOp>(l, chanType, out, chanOff, sizes, unitStrides);
          chan = ob.create<linalg::GenericOp>(
                       l, TypeRange{chanType}, ValueRange{}, ValueRange{chan},
                       ArrayRef<AffineMap>{id3}, iters,
                       [&](OpBuilder &eb, Location el, ValueRange args) {
                         Value r = emitEpilogue(eb, el, *epi, args[0], f);
                         eb.create<linalg::YieldOp>(el, r);
                       })
                     .getResult(0);
          out = ob.create<tensor::InsertSliceOp>(l, chan, out, chanOff, sizes, unitStrides);
        }
        ob.create<scf::YieldOp>(l, ValueRange{out});
      });
  return outer.getResult(0);
}
