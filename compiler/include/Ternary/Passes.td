#ifndef TERNARY_PASSES
#define TERNARY_PASSES

include "mlir/Pass/PassBase.td"

def TernaryConvRewrite : Pass<"ternary-conv-rewrite", "func::FuncOp"> {
  let summary = "Rewrite ternary-weight linalg.conv_2d_nchw_fchw into shift-and-add form";
  let description = [{
    Matches convs whose filter is a constant with every element in {-1, 0, +1}
    and (later) replaces them with per-output-channel add/sub generics.
    Step 1: analysis only -- reports which convs match.
  }];
  let dependentDialects = ["linalg::LinalgDialect", "tensor::TensorDialect",
                           "arith::ArithDialect"];
}

#endif // TERNARY_PASSES