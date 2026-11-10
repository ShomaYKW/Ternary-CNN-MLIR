#include "Ternary/Passes.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);       // so the parser accepts linalg/tensor/arith/...
  mlir::registerAllExtensions(registry);
  mlir::registerAllPasses();                 // canonicalize, cse, upstream lowering passes
  mlir::ternary::registerTernaryPasses();    // our --ternary-conv-rewrite
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "ternary-opt: ternary conv rewrite driver\n", registry));
}