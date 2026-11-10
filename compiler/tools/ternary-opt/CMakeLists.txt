get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)

add_llvm_executable(ternary-opt ternary-opt.cpp)
llvm_update_compile_flags(ternary-opt)
target_link_libraries(ternary-opt PRIVATE
  ${dialect_libs} ${conversion_libs} ${extension_libs}
  MLIROptLib
  TernaryPasses
)
mlir_check_all_link_libraries(ternary-opt)

target_link_libraries(ternary-opt PRIVATE
  ${dialect_libs} ${conversion_libs} ${extension_libs}
  MLIRRegisterAllDialects
  MLIRRegisterAllExtensions
  MLIRRegisterAllPasses
  MLIROptLib
  TernaryPasses
)