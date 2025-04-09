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
// VAddF32Op
//===----------------------------------------------------------------------===//

void VAddF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VAddF32Op::build(builder, state, resType, lhs, rhs, numElements);
}

LogicalResult VAddF32Op::canonicalize(VAddF32Op addOp, PatternRewriter &rewriter) {
  auto lhs = addOp.getLhs();
  auto rhs = addOp.getRhs();

  if (auto move_f32 = rhs.getDefiningOp<MOVEVF32Op>()) {
    rewriter.replaceOpWithNewOp<VAddSF32Op>(addOp, lhs, move_f32.getScalar(),
                                            addOp.getNumElemsAttr());
    return success();
  }

  DenseFPElementsAttr attr;
  if (matchPattern(rhs, m_Constant(&attr)) && attr.isSplat()) {
    Value splatValue = rewriter.create<arith::ConstantOp>(addOp.getLoc(),
                          rewriter.getF32FloatAttr(attr.getSplatValue<APFloat>().convertToFloat()));
    rewriter.replaceOpWithNewOp<VAddSF32Op>(addOp,
                                            lhs, splatValue,
                                            addOp.getNumElemsAttr());
    return success(); 
  } 
  return failure();
}

//===----------------------------------------------------------------------===//
// VAddSF32Op
//===----------------------------------------------------------------------===//

void VAddSF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
  Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VAddSF32Op::build(builder, state, resType, lhs, rhs, numElements);
}

//===----------------------------------------------------------------------===//
// VSubF32Op
//===----------------------------------------------------------------------===//
void VSubF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VSubF32Op::build(builder, state, resType, lhs, rhs, numElements);
}

//===----------------------------------------------------------------------===//
// VMulF32Op
//===----------------------------------------------------------------------===//

void VMulF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VMulF32Op::build(builder, state, resType, lhs, rhs, numElements);
}

LogicalResult VMulF32Op::canonicalize(VMulF32Op mulOp, PatternRewriter &rewriter) {
  auto lhs = mulOp.getLhs();
  auto rhs = mulOp.getRhs();

  if (auto move_f32 = rhs.getDefiningOp<MOVEVF32Op>()) {
    rewriter.replaceOpWithNewOp<VMulSF32Op>(mulOp,
                                            lhs, move_f32.getScalar(),
                                            mulOp.getNumElemsAttr());
    return success();
  }

  DenseFPElementsAttr attr;
  if (matchPattern(rhs, m_Constant(&attr)) && attr.isSplat()) {
    Value splatValue = rewriter.create<arith::ConstantOp>(mulOp.getLoc(),
                          rewriter.getF32FloatAttr(attr.getSplatValue<APFloat>().convertToFloat()));
    rewriter.replaceOpWithNewOp<VMulSF32Op>(mulOp,
                                            lhs, splatValue,
                                            mulOp.getNumElemsAttr());
    return success(); 
  }
  return failure();
}

//===----------------------------------------------------------------------===//
// VMulSF32Op
//===----------------------------------------------------------------------===//

void VMulSF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                       Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VMulSF32Op::build(builder, state, resType, lhs, rhs, numElements);
}

//===----------------------------------------------------------------------===//
// VDivF32Op
//===----------------------------------------------------------------------===//

void VDivF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VDivF32Op::build(builder, state, resType, lhs, rhs, numElements);
}

LogicalResult VDivF32Op::canonicalize(VDivF32Op divOp, PatternRewriter &rewriter) {
  auto lhs = divOp.getLhs();
  auto rhs = divOp.getRhs();
  auto numElems = divOp.getNumElemsAttr();

  Value recip = rewriter.create<VRecipF32Op>(divOp.getLoc(), rhs, numElems);

  if (matchPattern(lhs, m_OneFloat())) {
    rewriter.replaceOp(divOp, recip);
    return success();
  }

  rewriter.replaceOpWithNewOp<VMulF32Op>(divOp, lhs, recip, numElems);
  return success();
}

//===----------------------------------------------------------------------===//
// VRecipF32Op
//===----------------------------------------------------------------------===//

void VRecipF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                        Value operand, IntegerAttr numElements) {
  auto resType = operand.getType();
  VRecipF32Op::build(builder, state, resType, operand, numElements);
}

LogicalResult VRecipF32Op::canonicalize(VRecipF32Op recipOp, PatternRewriter &rewriter) {
  auto operand = recipOp.getOperand();
  if (auto addOp = operand.getDefiningOp<VAddF32Op>()) {
    // Recognize the sigmoid calculation:
    //    sigmoid(x) = 1 / (1 + expf(0 - x))
    auto lhs = addOp.getLhs();
    auto rhs = addOp.getRhs();
    
    if (!matchPattern(lhs, m_OneFloat()))
      std::swap(lhs, rhs);

    if (!matchPattern(lhs, m_OneFloat()))
      return failure();

    auto exp_f32 = rhs.getDefiningOp<VExpF32Op>();
    if (!exp_f32)
      return failure();

    auto subOp = exp_f32.getOperand().getDefiningOp<VSubF32Op>();
    if (!subOp) return failure();

    if (!matchPattern(subOp.getLhs(), m_AnyZeroFloat()))
      return failure();

    rewriter.replaceOpWithNewOp<VSigmoidF32Op>(recipOp, subOp.getRhs(),
                                               recipOp.getNumElemsAttr());
    return success();
  }
  return failure();
}

//===----------------------------------------------------------------------===//
// VExpF32Op
//===----------------------------------------------------------------------===//

void VExpF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value operand, IntegerAttr numElements) {
  auto resType = operand.getType();
  VExpF32Op::build(builder, state, resType, operand, numElements);
}

//===----------------------------------------------------------------------===//
// VRsqrtF32Op
//===----------------------------------------------------------------------===//

void VRsqrtF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value operand, IntegerAttr numElements) {
  auto resType = operand.getType();
  VRsqrtF32Op::build(builder, state, resType, operand, numElements);
}

//===----------------------------------------------------------------------===//
// VSqrtF32Op
//===----------------------------------------------------------------------===//

void VSqrtF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value operand, IntegerAttr numElements) {
  auto resType = operand.getType();
  VSqrtF32Op::build(builder, state, resType, operand, numElements);
}

//===----------------------------------------------------------------------===//
// SSQRTF32Op
//===----------------------------------------------------------------------===//

void SSQRTF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value operand) {
  auto resType = operand.getType();
  SSQRTF32Op::build(builder, state, resType, operand);
}

void VMaxF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VMaxF32Op::build(builder, state, resType, lhs, rhs, numElements);
}

//===----------------------------------------------------------------------===//
// VTanhF32Op
//===----------------------------------------------------------------------===//

void VTanhF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value operand, IntegerAttr numElements) {
  auto resType = operand.getType();
  VTanhF32Op::build(builder, state, resType, operand, numElements);
}

//===----------------------------------------------------------------------===//
// VSigmoidF32Op
//===----------------------------------------------------------------------===//

void VSigmoidF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                          Value operand, IntegerAttr numElements) {
  auto resType = operand.getType();
  VSigmoidF32Op::build(builder, state, resType, operand, numElements);
}

//===----------------------------------------------------------------------===//
// LoadF32Op
//===----------------------------------------------------------------------===//

LogicalResult LoadF32Op::canonicalize(LoadF32Op loadF32, PatternRewriter &rewriter) {
  auto srcVec = loadF32.getSrcVector();
  if (auto movOutToUB = srcVec.getDefiningOp<npu::MovOutToUBOp>()) {
    // Using scalar load to replace this.
    auto srcAddr = movOutToUB.getSrcAddr();
    auto sLoad = rewriter.create<LLVM::LoadOp>(loadF32.getLoc(), loadF32.getType(), srcAddr);
    rewriter.replaceOp(loadF32, sLoad);
    return success();
  }
  return failure();
}