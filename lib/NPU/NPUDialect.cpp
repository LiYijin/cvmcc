#include "NPU/NPUDialect.h"
#include "mlir/IR/DialectImplementation.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"

#include <cassert>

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


namespace {

static FailureOr<Value> scalarize(OpBuilder& builder, Value vector) {
  if (!isa<VectorType>(vector.getType()))
    return failure();
  
  if (auto movevf32 = vector.getDefiningOp<MOVEVF32Op>()) {
    return movevf32.getScalar();
  }

  DenseFPElementsAttr attr;
  if (matchPattern(vector, m_Constant(&attr)) && attr.isSplat()) {
    Value splatValue = builder.create<arith::ConstantOp>(
          builder.getUnknownLoc(), builder.getF32FloatAttr(attr.getSplatValue<APFloat>().convertToFloat()));
    return splatValue;
  }

  return failure();
}

template <typename VecF32Op>
struct ScalarizeBinaryPattern : public OpRewritePattern<VecF32Op> {
  using OpRewritePattern<VecF32Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(VecF32Op op, PatternRewriter& rewriter) const override {
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();

    auto scalarLhs = scalarize(rewriter, lhs);
    auto scalarRhs = scalarize(rewriter, rhs);

    if (succeeded(scalarLhs)) {
      lhs = scalarLhs.value();
      rhs = scalarRhs.value_or(rhs);

      if (!isa<VectorType>(rhs.getType())) {
        Value res;
        Type resTy = rhs.getType();

        if (std::is_same<VecF32Op, npu::VAddF32Op>().value) {
          res = rewriter.create<emitc::AddOp>(op.getLoc(), resTy, lhs, rhs);
        } else if (std::is_same<VecF32Op, npu::VSubF32Op>().value) {
          res = rewriter.create<emitc::SubOp>(op.getLoc(), resTy, lhs, rhs);
        } else {
          assert((std::is_same<VecF32Op, npu::VMulF32Op>().value == true));
          res = rewriter.create<emitc::MulOp>(op.getLoc(), resTy, lhs, rhs);
        }
        rewriter.replaceOpWithNewOp<npu::MOVEVF32Op>(op, op.getType(), res, op.getNumElems());
        return success();
      }

      if (!std::is_same<VecF32Op, npu::VSubF32Op>().value) {
        rewriter.replaceOpWithNewOp<VecF32Op>(op,
          rhs, scalarLhs.value(), op.getNumElemsAttr());
        return success();
      }
    }

    if (succeeded(scalarRhs)) {
      rewriter.replaceOpWithNewOp<VecF32Op>(op,
          lhs, scalarRhs.value(), op.getNumElemsAttr());
      return success();
    }

    return failure();
  }
};

struct ScalarizeFusionOp : public OpRewritePattern<VFusionF32Op> {
  using OpRewritePattern<VFusionF32Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(VFusionF32Op fusionOp, PatternRewriter &rewriter) const override {
    auto src0 = fusionOp.getSrc0();

    auto src1 = scalarize(rewriter, fusionOp.getSrc1());
    auto src2 = scalarize(rewriter, fusionOp.getSrc2());

    if (failed(src1) && failed(src2))
      return failure();
    
    auto newSrc1 = src1.value_or(fusionOp.getSrc1());
    auto newSrc2 = src2.value_or(fusionOp.getSrc2());

    IntegerAttr numSegAttr;
    if (auto vecType = dyn_cast<VectorType>(newSrc1.getType())) {
      numSegAttr = rewriter.getI32IntegerAttr(vecType.getNumElements());
    } else if (auto vecType = dyn_cast<VectorType>(newSrc2.getType())) {
      numSegAttr = rewriter.getI32IntegerAttr(vecType.getNumElements());
    }

    rewriter.replaceOpWithNewOp<VFusionF32Op>(fusionOp,
        fusionOp.getType(), src0, newSrc1, newSrc2,
        fusionOp.getKind(), fusionOp.getNumSrcElems(), numSegAttr);
    return success();
  }
};

template <typename VecF32Op>
struct VectorOpFusionPattern : public OpRewritePattern<VecF32Op> {
  using OpRewritePattern<VecF32Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(VecF32Op op, PatternRewriter &rewriter) const override {
    auto lhs = op.getLhs();
    auto rhs = op.getRhs();

    auto kind = getOpKind(op.getOperation());
    auto lhsKind = getOpKind(lhs);
    auto rhsKind = getOpKind(rhs);

    Value src0, src1, src2;
    std::string fusionKind;

    assert(kind != "");

    if (lhsKind != "") {
      fusionKind = llvm::formatv("FUSION_F{0}{1}", lhsKind, kind).str();
      
      auto lhsOp = lhs.getDefiningOp();
      src0 = lhsOp->getOperand(0);
      src1 = lhsOp->getOperand(1);
      src2 = rhs;
    } else if (rhsKind != "" && kind != "S") {
      fusionKind = llvm::formatv("FUSION_F{0}{1}", rhsKind, kind).str();

      auto rhsOp = rhs.getDefiningOp();
      
      src0 = rhsOp->getOperand(0);
      src1 = rhsOp->getOperand(1);
      src2 = lhs;
    } else {
      return failure();
    }

    // `FUSION_FMM` is not supported by bang-c!! 
    if (fusionKind == "FUSION_FMM")
      return failure();

    auto scalarized = scalarize(rewriter, src1);
    if (succeeded(scalarized))
      src1 = scalarized.value();
  
    scalarized = scalarize(rewriter, src2);
    if (succeeded(scalarized))
      src2 = scalarized.value();

    IntegerAttr numSegElemsAttr;
    if (isa<VectorType>(src1.getType()) || isa<VectorType>(src2.getType()))
      numSegElemsAttr = op.getNumElemsAttr();
    
    rewriter.replaceOpWithNewOp<VFusionF32Op>(op, op.getType(),
        src0, src1, src2, fusionKind, op.getNumElems(), numSegElemsAttr);
    return success();
  }

private:
  StringRef getOpKind(Value value) const {
    return getOpKind(value.getDefiningOp());
  }

  StringRef getOpKind(Operation *op) const {
    if (!op) return "";

    return llvm::TypeSwitch<Operation*, StringRef>(op)
      .Case([](VAddF32Op addOp) { return "A"; })
      .Case([](VSubF32Op subOp) { return "S"; })
      .Case([](VMulF32Op mulOp) { return "M"; })
      .Default([](Operation *op) { return ""; });
  }
};

// template <typename T, typename ST>
// struct ScalarizeUnaryPattern : public OpRewritePattern<T> {
//   using OpRewritePattern<T>::OpRewritePattern;

//   LogicalResult
//   matchAndRewrite(T op, PatternRewriter &rewriter) const override {
//     auto scalarized = scalarize(op->getOperand(0));
//     if (succeeded(scalarized)) {
//       auto input = rewriter.create<ST>(op.getLoc(), scalarized.value());
//       rewriter.replaceOpWithNewOp<npu::MOVEVF32Op>(op, op.getType(), input, op.getNumElems());
//       return success();
//     }
//     return failure();
//   }
// };
}

//===----------------------------------------------------------------------===//
// VAddF32Op
//===----------------------------------------------------------------------===//

void VAddF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VAddF32Op::build(builder, state, resType, lhs, rhs, numElements);
}

void VAddF32Op::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  results.add<ScalarizeBinaryPattern<VAddF32Op>,
              VectorOpFusionPattern<VAddF32Op>>(context);
}

//===----------------------------------------------------------------------===//
// VSubF32Op
//===----------------------------------------------------------------------===//
void VSubF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VSubF32Op::build(builder, state, resType, lhs, rhs, numElements);
}

void VSubF32Op::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  results.add<ScalarizeBinaryPattern<VSubF32Op>,
              VectorOpFusionPattern<VSubF32Op>>(context);
}

//===----------------------------------------------------------------------===//
// VMulF32Op
//===----------------------------------------------------------------------===//

void VMulF32Op::build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      Value lhs, Value rhs, IntegerAttr numElements) {
  auto resType = lhs.getType();
  VMulF32Op::build(builder, state, resType, lhs, rhs, numElements);
}

void VMulF32Op::getCanonicalizationPatterns(RewritePatternSet &results,
                                            MLIRContext *context) {
  results.add<ScalarizeBinaryPattern<VMulF32Op>,
              VectorOpFusionPattern<VMulF32Op>>(context);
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
    Value lhs = addOp.getLhs();
    Value rhs = addOp.getRhs();
    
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

  if (auto sqrtOp = operand.getDefiningOp<VSqrtF32Op>()) {
    rewriter.replaceOpWithNewOp<npu::VRsqrtF32Op>(recipOp,
        recipOp.getType(), sqrtOp.getOperand(), recipOp.getNumElems());
    return success();
  }

  auto scalarized = scalarize(rewriter, operand);
  if (succeeded(scalarized)) {
    auto loc = recipOp.getLoc();
    auto cst = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(1.0f));
    auto res = rewriter.create<arith::DivFOp>(loc, cst, scalarized.value());
    rewriter.replaceOpWithNewOp<npu::MOVEVF32Op>(recipOp, recipOp.getType(), res, recipOp.getNumElems());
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

  auto scalarized = scalarize(rewriter, srcVec);
  if (succeeded(scalarized)) {
    rewriter.replaceOp(loadF32, scalarized.value());
    return success();
  }
  return failure();
}

//===----------------------------------------------------------------------===//
// VFusionF32Op
//===----------------------------------------------------------------------===//

void VFusionF32Op::getCanonicalizationPatterns(RewritePatternSet &results,
                                               MLIRContext *context) {
  results.add<ScalarizeFusionOp>(context);
}

//===----------------------------------------------------------------------===//
// MovUBToUBReadOp
//===----------------------------------------------------------------------===//

LogicalResult MovUBToUBReadOp::canonicalize(MovUBToUBReadOp op, PatternRewriter &rewriter) {
  // If the `mov_ub_to_ub_read` is following a `mov_ub_to_ub_write` directly and the addresses
  // are equal to each other's, replace current op with the value to store of prev op.
  if (auto writeOp = dyn_cast_or_null<MovUBToUBWriteOp>(op->getPrevNode())) {
    if (writeOp.getDstAddr() == op.getSrcAddr()) {
      rewriter.replaceOp(op, writeOp.getValueToStore());
      return success();
    }
  }

  return failure();
}