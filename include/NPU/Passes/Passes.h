#ifndef NPU_DIALECT_NPU_PASSES_H
#define NPU_DIALECT_NPU_PASSES_H

#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "NPU/NPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include <memory>

namespace mlir {
class PatternRewriter;
class RewritePatternSet;
class DominanceInfo;

namespace npu {
// std::unique_ptr<Pass>
// createTranslateNPUToLLVMPass(std::string npuIRDumpFile = "ascend-file.ll",
//                              unsigned vectorizeSize = 1);

std::unique_ptr<Pass> createNPUOptimizationPass();
std::unique_ptr<Pass> createPreInlinerPass();
std::unique_ptr<Pass> createPostInlinerPass();
} // end namespace npu
} // end namespace mlir


namespace mlir {
// Forward declaration from Dialect.h
template <typename ConcreteDialect>
void registerDialect(DialectRegistry &registry);

namespace memref {
class MemRefDialect;
} // end namespace memref

namespace npu {
class NPUDialect;
} // end namespace npu

namespace LLVM {
class LLVMDialect;
}

#define GEN_PASS_REGISTRATION
#include "NPU/Passes/Passes.h.inc"
  
} // end namespace mlir

#endif // NPU_DIALECT_NPU_PASSES_H