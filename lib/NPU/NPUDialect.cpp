#include "NPU/NPUDialect.h"
#include "mlir/IR/DialectImplementation.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/Support/CommandLine.h"

using namespace mlir;
using namespace mlir::npu;

// Get NPU dialect implementation.
#include "NPU/NPUDialect.cpp.inc"

// Dialect initialization, get NPU ops list.
void NPUDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "NPU/NPU.cpp.inc"
      >();
}

// Get NPU ops classes implementation.
#define GET_OP_CLASSES
#include "NPU/NPU.cpp.inc"

//===----------------------------------------------------------------------===//
// ConstantOp
//===----------------------------------------------------------------------===//

void VAddF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state, Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VAddF32Op::build(builder, state, resType, lhs, rhs, numElements);
}