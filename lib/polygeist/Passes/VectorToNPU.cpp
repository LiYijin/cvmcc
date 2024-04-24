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

struct ArithAddfToNPULowering : public OpConversionPattern<arith::AddFOp> {
  using OpConversionPattern<arith::AddFOp>::OpConversionPattern;
  ArithAddfToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<arith::AddFOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(arith::AddFOp addOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto lhsValue = addOp.getLhs();
    auto rhsValue = addOp.getRhs();
    auto lhsType = lhsValue.getType();
    auto rhsType = rhsValue.getType();
    auto lhsVecType = llvm::dyn_cast_if_present<VectorType>(lhsType);
    auto rhsVecType = llvm::dyn_cast_if_present<VectorType>(rhsType);
    CHECK_NULLPTR(lhsVecType);
    CHECK_NULLPTR(rhsVecType);
    
    if(lhsVecType.getShape().size() != 1 || rhsVecType.getShape().size() != 1) {
      ICT_ERROR("ArithAddfToNPULowering: vector shape is not 1\n");
      exit(-1);
    }
    auto numElements = lhsVecType.getShape()[0];
    rewriter.replaceOpWithNewOp<mlir::npu::VAddF32Op>(addOp, lhsValue, rhsValue, rewriter.getI32IntegerAttr(numElements));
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
               ArithAddfToNPULowering>(typeConverter, &ctx);
}