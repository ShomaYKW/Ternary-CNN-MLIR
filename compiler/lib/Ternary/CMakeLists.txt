add_mlir_library(TernaryPasses
  TernaryConvRewrite.cpp
  EpilogueFusion.cpp
  TableTM.cpp

  ADDITIONAL_HEADER_DIRS ${PROJECT_SOURCE_DIR}/include/Ternary
  DEPENDS TernaryPassIncGen

  LINK_LIBS PUBLIC
    MLIRArithDialect
    MLIRFuncDialect
    MLIRLinalgDialect
    MLIRTensorDialect
    MLIRIR
    MLIRPass
    MLIRTransformUtils
    MLIRSCFDialect
    MLIRVectorDialect
)