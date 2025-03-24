#ifndef NPU_DIALECT_NPU_PASSES_H
#define NPU_DIALECT_NPU_PASSES_H

#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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
std::unique_ptr<Pass>
createTranslateNPUToLLVMPass(std::string npuIRDumpFile = "ascend-file.ll",
                             unsigned vectorizeSize = 1);

std::unique_ptr<Pass> createSimplifyNPUPass();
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

namespace arith {
class ArithDialect;
} // end namespace arith

namespace omp {
class OpenMPDialect;
} // end namespace omp

namespace polygeist {
class PolygeistDialect;
} // end namespace polygeist

namespace scf {
class SCFDialect;
} // end namespace scf

namespace cf {
class ControlFlowDialect;
} // end namespace cf

namespace math {
class MathDialect;
} // end namespace math

namespace func {
class FuncDialect;
}

namespace affine {
class AffineDialect;
}

#define GEN_PASS_REGISTRATION
#include "NPU/Passes/Passes.h.inc"
  
} // end namespace mlir

#endif // NPU_DIALECT_NPU_PASSES_H