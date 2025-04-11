add_mlir_dialect_library(MLIRNPU
NPUDialect.cpp
NPUToLLVMIRTranslation.cpp
MyDebug.cpp
NPUToCppTranslation.cpp

ADDITIONAL_HEADER_DIRS
${PROJECT_SOURCE_DIR}/include
${PROJRCT_BINARY_DIR}/include

# DEPENDS
# MLIRNPUIncGen

LINK_LIBS_PUBLIC
MLIRIR
MLIRSupport
MLIRLLVMDialect
MLIRArithDialect
MLIRControlFlowDialect
MLIREmitCDialect
MLIRFuncDialect
MLIRSCFDialect
MLIRMathDialect
MLIRGPUDialect

LINK_COMPONENTS
Demangle
)

add_subdirectory(Passes)