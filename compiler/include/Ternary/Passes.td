#ifndef TERNARY_PASSES
#define TERNARY_PASSES

include "mlir/Pass/PassBase.td"

def TernaryConvRewrite : Pass<"ternary-conv-rewrite", "func::FuncOp"> {
  let summary = "Rewrite constant-filter convolutions into shift-and-add form";
  let description = [{
    Anchors: linalg.conv_2d_nchw_fchw and linalg.depthwise_conv_2d_nchw_chw.
    Ternary filters -> add/sub with zero taps skipped, either unrolled per channel
    (strategy=unrolled, A), as one gather loop over int32 tap tables (strategy=table, B),
    or tap-major over the same kind of table (strategy=table-tm, B2: per channel, a runtime
    loop over its taps, each adding one strided input slice to the whole channel).
    Non-ternary constant filters -> dense restructure (acc + x*w) if restructure-dense
    (hybrid, the default).
    fuse-epilogue: the per-channel scale/bias chain after the conv (and a trailing ReLU)
    is emitted inside the rewritten body instead of as separate elementwise ops.
  }];
  let dependentDialects = ["linalg::LinalgDialect", "tensor::TensorDialect",
                           "arith::ArithDialect", "scf::SCFDialect",
                           "vector::VectorDialect"];
  let options = [
    Option<"report", "report", "bool", /*default=*/"false",
           "Print a per-conv report (kind, nnz, sparsity, what was emitted)">,
    Option<"skipZeros", "skip-zeros", "bool", /*default=*/"true",
           "true: ternary convs use add/sub and skip zeros. false: every constant conv "
           "is emitted as acc + x*w with all taps (A-dense ablation)">,
    Option<"restructureDense", "restructure-dense", "bool", /*default=*/"true",
           "With skip-zeros=true: also rewrite NON-ternary constant convs as acc + x*w "
           "(hybrid mode, default). false: leave them as stock convs">,
    Option<"fuseEpilogue", "fuse-epilogue", "bool", /*default=*/"false",
           "Fuse the per-channel mul/add/sub chain after each rewritten conv, and a "
           "trailing ReLU, into the conv body (stops at anything else, e.g. a residual add)">,
    Option<"chainSlices", "chain-slices", "bool", /*default=*/"false",
           "true: write channels in place via extract/insert_slice chain (no copy, "
           "O(F^2) bufferization). false: independent channel tensors + one tensor.concat "
           "(one copy, linear bufferization)">,
    Option<"strategy", "strategy", "std::string", /*default=*/"\"unrolled\"",
           "Ternary convs: 'unrolled' (A: one add/sub generic per channel), "
           "'table' (B: one generic per conv, int32 tap tables, gather loop) or "
           "'table-tm' (B2: tap-major table, one elementwise slice update per tap)">
  ];
}

#endif // TERNARY_PASSES