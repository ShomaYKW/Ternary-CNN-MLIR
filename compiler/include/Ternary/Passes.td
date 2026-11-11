#ifndef TERNARY_PASSES
#define TERNARY_PASSES

include "mlir/Pass/PassBase.td"

def TernaryConvRewrite : Pass<"ternary-conv-rewrite", "func::FuncOp"> {
  let summary = "Rewrite ternary-weight linalg.conv_2d_nchw_fchw into shift-and-add form";
  let description = [{
    Matches convs whose filter is a constant with every element in {-1, 0, +1}
    and replaces each with one add/sub linalg.generic per output channel.
  }];
  let dependentDialects = ["linalg::LinalgDialect", "tensor::TensorDialect",
                           "arith::ArithDialect"];
  let options = [
    Option<"report", "report", "bool", /*default=*/"false",
           "Print a per-conv match report (ternary or not, nnz, sparsity)">
  ];
}

#endif // TERNARY_PASSES