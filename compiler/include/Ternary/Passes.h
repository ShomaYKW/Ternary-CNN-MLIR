#ifndef TERNARY_PASSES_H
#define TERNARY_PASSES_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir::ternary {

#define GEN_PASS_DECL
#include "Ternary/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "Ternary/Passes.h.inc"

} // namespace mlir::ternary

#endif // TERNARY_PASSES_H