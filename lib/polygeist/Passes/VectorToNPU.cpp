//===- VectorToNPU.cpp - Convert Vector to NPU Dialect --------===//
//
// This file implements the conversion of the Vector dialect ops to the NPU
// dialect ops.
//
//===----------------------------------------------------------------------===//

#include "polygeist/Passes/VectorToNPU.h"
#include "NPU/NPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Transforms/DialectConversion.h"
#include "NPU/MyDebug.h"

using namespace mlir;

struct VectorTransferWriteToNPULowering
    : public OpConversionPattern<vector::TransferWriteOp> {

  using OpConversionPattern<vector::TransferWriteOp>::OpConversionPattern;
  VectorTransferWriteToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<vector::TransferWriteOp>(typeConverter, ctx) {}

  LogicalResult matchAndRewrite(vector::TransferWriteOp writeOp,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const final {
    if(!llvm::isa<MemRefType>(writeOp.getSource().getType())) {
      ICT_ERROR("VectorTransferWriteToNPULowering: source type is not a memref type");
      exit(-1);
    }
    
    // Create gep instruction.
    LLVM::GEPOp gepOp = rewriter.create<mlir::LLVM::GEPOp>(
        writeOp.getLoc(), mlir::LLVM::LLVMPointerType::get(writeOp.getContext(), 1),
        writeOp.getSource().getType().getElementType(), adaptor.getSource(),
        adaptor.getIndices());

    auto vecValue = writeOp.getVector();
    if(!vecValue.getType().isa<VectorType>()) {
      ICT_ERROR("VectorTransferWriteToNPULowering: vector type is not a vector type\n");
      exit(-1);
    }
    if(vecValue.getType().getShape().size() != 1) {
      ICT_ERROR("VectorTransferWriteToNPULowering: vector shape is not 1\n");
      exit(-1);
    }
    auto numElements = vecValue.getType().getShape()[0];

    rewriter.replaceOpWithNewOp<mlir::npu::MovUBToOutOp>(
        writeOp, gepOp, writeOp.getVector(), numElements);
    return success();
  }
};

struct VectorTransferReadToNPULowering
    : public OpConversionPattern<vector::TransferReadOp> {

  using OpConversionPattern<vector::TransferReadOp>::OpConversionPattern;
  VectorTransferReadToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<vector::TransferReadOp>(typeConverter, ctx) {}

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const final {
    if(!llvm::isa<MemRefType>(readOp.getSource().getType()))
      return failure();
    
    // Create gep instruction.
    LLVM::GEPOp gepOp = rewriter.create<mlir::LLVM::GEPOp>(
        readOp.getLoc(), mlir::LLVM::LLVMPointerType::get(readOp.getContext(), 1),
        readOp.getSource().getType().getElementType(), adaptor.getSource(),
        adaptor.getIndices());

    // According to the readOp's indices, decide add gep instr or not.
    auto vecValue = readOp.getVector();
    if(!vecValue.getType().isa<VectorType>()) {
      ICT_ERROR("VectorTransferReadToNPULowering: vector type is not a vector type\n");
      exit(-1);
    }
    if(vecValue.getType().getShape().size() != 1) {
      ICT_ERROR("VectorTransferReadToNPULowering: vector shape is not 1\n");
      exit(-1);
    }
    auto numElements = vecValue.getType().getShape()[0];

    rewriter.replaceOpWithNewOp<mlir::npu::MovOutToUBOp>(
        readOp, vecValue.getType(), gepOp, numElements);
    return success();
  }
};

struct vectorBroadcastToNPULowering : public OpConversionPattern<vector::BroadcastOp> {
  using OpConversionPattern<vector::BroadcastOp>::OpConversionPattern;
  vectorBroadcastToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<vector::BroadcastOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(vector::BroadcastOp broadcastOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("vectorBroadcastToNPULowering\n");
    auto sourceValue = broadcastOp.getSource();
    auto resVectorValue = broadcastOp.getVector();
    auto resVectorType = resVectorValue.getType();
    auto resVectorTypePtr = llvm::dyn_cast_if_present<VectorType>(resVectorType);
    CHECK_NULLPTR(resVectorTypePtr);
    if(resVectorTypePtr.getShape().size() != 1) {
      ICT_ERROR("vectorBroadcastToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = resVectorTypePtr.getShape()[0];
    rewriter.replaceOpWithNewOp<npu::MOVEVF32Op>(
        broadcastOp, resVectorTypePtr, sourceValue, rewriter.getI32IntegerAttr(numElements));

    return success();
  }
};


/****** The following is Arith dialect convert to NPU dialect******/

template <typename SourceOp, typename TargetOp>
struct ArithBinaryOpToNPULowering : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;
  // ArithBinaryOpToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
  //   : OpConversionPattern<SourceOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(SourceOp binaryOp, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto lhsValue = binaryOp.getLhs();
    auto rhsValue = binaryOp.getRhs();
    auto lhsType = lhsValue.getType();
    auto rhsType = rhsValue.getType();
    auto lhsVecType = llvm::dyn_cast_if_present<VectorType>(lhsType);
    auto rhsVecType = llvm::dyn_cast_if_present<VectorType>(rhsType);
    CHECK_NULLPTR(lhsVecType);
    CHECK_NULLPTR(rhsVecType);
    
    if(lhsVecType.getShape().size() != 1 || rhsVecType.getShape().size() != 1) {
      ICT_ERROR("ArithBinaryOpToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = lhsVecType.getShape()[0];
    rewriter.replaceOpWithNewOp<TargetOp>(
        binaryOp, lhsValue, rhsValue, rewriter.getI32IntegerAttr(numElements));
    return success();
  }
};

using ArithAddFToNPULowering = ArithBinaryOpToNPULowering<arith::AddFOp, npu::VAddF32Op>;
using ArithSubFToNPULowering = ArithBinaryOpToNPULowering<arith::SubFOp, npu::VSubF32Op>;
using ArithMulFToNPULowering = ArithBinaryOpToNPULowering<arith::MulFOp, npu::VMulF32Op>;
using ArithDivFToNPULowering = ArithBinaryOpToNPULowering<arith::DivFOp, npu::VDivF32Op>;

template <typename SourceOp, typename TargetOp>
struct ArithUnaryOpToNPULowering : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;
  ArithUnaryOpToNPULowering(const LLVMTypeConverter &typeConverter,
                            MLIRContext *ctx)
      : OpConversionPattern<SourceOp>(typeConverter, ctx) {}
  LogicalResult
  matchAndRewrite(SourceOp unaryOp, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto operandValue = unaryOp.getOperand();
    auto operandType = operandValue.getType();
    auto operandVecType = llvm::dyn_cast_if_present<VectorType>(operandType);
    CHECK_NULLPTR(operandVecType);

    if (operandVecType.getShape().size() != 1) {
      ICT_ERROR("ArithUnaryOpToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = operandVecType.getShape()[0];
    rewriter.replaceOpWithNewOp<TargetOp>(
        unaryOp, operandValue, rewriter.getI32IntegerAttr(numElements));
    return success();
  }
};

using MathExpToNPULowering = ArithUnaryOpToNPULowering<math::ExpOp, npu::VExpF32Op>;
using MathTanhToNPULowering = ArithUnaryOpToNPULowering<math::TanhOp, npu::VTanhF32Op>;

/****** The following is GPU dialect convert to NPU dialect******/
struct GPUBlockIdToNPULowering : public OpConversionPattern<gpu::BlockIdOp> {
  using OpConversionPattern<gpu::BlockIdOp>::OpConversionPattern;
  GPUBlockIdToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<gpu::BlockIdOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(gpu::BlockIdOp blockIdOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if(blockIdOp.getDimension() != gpu::Dimension::x) {
      ICT_ERROR("GPUBlockIdToNPULowering: block id dimension is not x\n");
      exit(-1);
    }
    rewriter.replaceOpWithNewOp<npu::BlockIdOp>(blockIdOp, rewriter.getIndexType());
    return success();
  }
};

// NOTE:: This function only processes vector transfer ops(i.e. read data from
// global memory or write data to global memory). Because the typeConverter will
// convert MemRef type to llvm.ptr with addrspace 1.
void mlir::populateVectorToNPUPatterns(RewritePatternSet &patterns,
                                        MLIRContext &ctx, const LLVMTypeConverter &typeConverter) {
  patterns.add<VectorTransferReadToNPULowering,
               VectorTransferWriteToNPULowering,
               vectorBroadcastToNPULowering,
               ArithAddFToNPULowering, 
               ArithSubFToNPULowering,
               ArithMulFToNPULowering,
               ArithDivFToNPULowering,
               MathExpToNPULowering,
               MathTanhToNPULowering,
               GPUBlockIdToNPULowering
              >(typeConverter, &ctx);
}