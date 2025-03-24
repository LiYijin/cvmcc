//===- VectorToNPU.cpp - Convert Vector to NPU Dialect --------===//
//
// Update: This file now implements the conversion of the other dialects ops to
// the NPU dialect ops.
//
// This file implements the conversion of the Vector dialect ops to the NPU
// dialect ops.
//
//===----------------------------------------------------------------------===//

#include "polygeist/Passes/VectorToNPU.h"
#include "NPU/NPUDialect.h"
#include "polygeist/Dialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Transforms/DialectConversion.h"
#include "NPU/MyDebug.h"
#include <queue>

using namespace mlir;

/****** The following is Vector dialect convert to NPU dialect******/
struct VectorTransferWriteToNPULowering
    : public OpConversionPattern<vector::TransferWriteOp> {

  using OpConversionPattern<vector::TransferWriteOp>::OpConversionPattern;
  VectorTransferWriteToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<vector::TransferWriteOp>(typeConverter, ctx) {}

  // Value getMaskedNumElements(vector::TransferWriteOp writeOp, mlir::TypedValue<mlir::VectorType> &vecValue) const {
  //   // auto maskNum = writeOp.getAttr("maskNum").cast<IntegerAttr>();
  //   auto maskNumAttr = writeOp->getAttr("maskNum");
  //   // get the writeOp's parent operation, and iterate it, find the op that has the same
  //   // maskNum attribute, and has "generate_mask_op" attribute.
  //   auto parentOp = writeOp->getParentOp();
  //   Operation *maskOp = nullptr;
  //   for(auto &op : parentOp->getRegion(0).front()) {
  //     if(op.getAttr("maskNum") == maskNumAttr && op.getAttr("generate_mask_op")) {
  //       maskOp = &op;
  //       break;
  //     }
  //   }
  //   if(maskOp == nullptr) {
  //     ICT_ERROR("VectorTransferWriteToNPULowering: has not find maskOp!\n");
  //     exit(-1);
  //   }
  //   if(dyn_cast<mlir::arith::MaxSIOp>(maskOp) == nullptr) {
  //     ICT_ERROR("VectorTransferWriteToNPULowering: maskOp is not a MaxSIOp\n");
  //     exit(-1);
  //   }
  //   auto maxSIOp = dyn_cast<mlir::arith::MaxSIOp>(maskOp);
  //   // if(isa<mlir::IntegerType>(maxSIOp.getResult().getType())) {
  //   //   // convert the result to IntegerType.
  //   //   auto result = maxSIOp.getResult();
  //   //   auto integerType = mlir::IntegerType::get(result.getContext(), 32);
  //   // }
  //   return maxSIOp.getResult();
  // }

  LogicalResult matchAndRewrite(vector::TransferWriteOp writeOp,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("VectorTransferWriteToNPULowering: process op: \n");
    writeOp.dump();
    if(!llvm::isa<MemRefType>(writeOp.getSource().getType())) {
      ICT_ERROR("VectorTransferWriteToNPULowering: source type is not a memref type");
      exit(-1);
    }

    if(writeOp->hasAttr("atomic_addf")) {
      // This transfer_write is an atomic addf operation, we should lower it to
      // npu.atomic_add_f32. The following code is copied from
      // MemRefAtomicRMWToNPULowering, and changed a little for `writeOp`.

      // Create gep instruction.
      LLVM::GEPOp gepOp = rewriter.create<mlir::LLVM::GEPOp>(
          writeOp.getLoc(),
          mlir::LLVM::LLVMPointerType::get(writeOp.getContext(), 1),
          writeOp.getSource().getType().getElementType(), adaptor.getSource(),
          adaptor.getIndices());

      auto vectorValue = writeOp.getVector();
      if (!vectorValue.getType().isa<VectorType>()) {
        //ICT_ERROR(
        //    "MemRefAtomicRMWToNPULowering: vector type is not a vector type\n");
        //exit(-1);
        return failure();
      }

      auto vecType = llvm::dyn_cast_if_present<VectorType>(vectorValue.getType());
      CHECK_NULLPTR(vecType);
      if (vecType.getShape().size() != 1) {
        ICT_ERROR("VectorTransferWriteToNPULowering: vector shape is not 1\n");
        exit(-1);
      }

      auto numElements = vecType.getShape()[0];

      rewriter.create<mlir::npu::AtomicAddF32Op>(writeOp.getLoc(), gepOp,
                                                vectorValue, numElements);
      rewriter.eraseOp(writeOp);

      return success();
    }
    
    // get adaptor.getSource()'s addrspace.
    auto sourcePtrType = llvm::dyn_cast<LLVM::LLVMPointerType>(adaptor.getSource().getType());
    CHECK_NULLPTR(sourcePtrType);
    unsigned srcPtrAddrspace = sourcePtrType.getAddressSpace();
    llvm::errs() << "VectorTransferWriteToNPULowering: "
                    "sourcePtrType->getAddressSpace(): "
                 << srcPtrAddrspace << "\n";

    // Create gep instruction.
    LLVM::GEPOp gepOp = rewriter.create<mlir::LLVM::GEPOp>(
        writeOp.getLoc(), mlir::LLVM::LLVMPointerType::get(writeOp.getContext(), srcPtrAddrspace),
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

    if (srcPtrAddrspace == 1) {
      // If the source pointer's addrspace is 1, we should use npu.mov_ub_to_out
      // to move the data from UB to global memory.
      // if(writeOp->getAttr("maskNum") == nullptr) {
      //   ICT_DEBUG("VectorTransferWriteToNPULowering: this writeOp has no mask\n");
      //   rewriter.replaceOpWithNewOp<mlir::npu::MovUBToOutOp>(
      //       writeOp, gepOp, vecValue, numElements);
      // } else {
      //   ICT_DEBUG("VectorTransferWriteToNPULowering: this writeOp has mask\n");
      //   auto numElements = getMaskedNumElements(writeOp, vecValue);
      //   rewriter.replaceOpWithNewOp<mlir::npu::MovUBToOutVariableOp>(
      //       writeOp, gepOp, vecValue, numElements);
      // }

      // if writeOp has mask, replace op with npu::MovUBToOutMaskedOp,
      // otherwise, replace it with npu::MovUBToOutOp.
      if(writeOp.getMask() != nullptr) {
        rewriter.replaceOpWithNewOp<mlir::npu::MovUBToOutMaskedOp>(
            writeOp, gepOp, vecValue, numElements, writeOp.getMask());
      } else {
        rewriter.replaceOpWithNewOp<mlir::npu::MovUBToOutOp>(
            writeOp, gepOp, vecValue, numElements);
      }
      
      // rewriter.replaceOpWithNewOp<mlir::npu::MovUBToOutOp>(
      //     writeOp, gepOp, vecValue, numElements);
    } else if (srcPtrAddrspace == 6) {
      // If the source pointer's addrspace is 6, we should use
      // npu.mov_ub_to_ub_write to move the data from UB(vector) to UB(ptr)
      // write.
      rewriter.replaceOpWithNewOp<mlir::npu::MovUBToUBWriteOp>(
          writeOp, gepOp, vecValue, numElements);
    } else {
      ICT_ERROR("VectorTransferWriteToNPULowering: "
                "sourcePtrType->getAddressSpace() is not 1 or 6\n");
      exit(-1);
    }
    return success();
  }
};

struct VectorTransferReadToNPULowering
    : public OpConversionPattern<vector::TransferReadOp> {

  using OpConversionPattern<vector::TransferReadOp>::OpConversionPattern;
  VectorTransferReadToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<vector::TransferReadOp>(typeConverter, ctx) {}

  scf::ForOp getOutMostScfForOpOfOp(mlir::Operation *op) const {
    CHECK_NULLPTR(op);
    if (llvm::isa<scf::ForOp>(op)) {
      ICT_ERROR("VectorTransferReadToNPULowering::getOutMostScfForOpOfOp(): op "
                "is a scf.for op\n");
      exit(-1);
    }
    auto forOp = op->getParentOfType<scf::ForOp>();
    CHECK_NULLPTR(forOp);
    auto parentForOp = forOp->getParentOfType<scf::ForOp>();
    while (parentForOp != nullptr) {
      forOp = parentForOp;
      parentForOp = forOp->getParentOfType<scf::ForOp>();
    }
    return forOp;
  }

  bool opARelatedWithValueB(Operation *opA, Value valueB) const {
    bool opAIsRelated = false;
    std::queue<Operation *> usersQueue;
    for (auto user : valueB.getUsers()) {
      usersQueue.push(user);
    }
    while (!usersQueue.empty()) {
      auto user = usersQueue.front();
      usersQueue.pop();
      if (user == opA) {
        opAIsRelated = true;
        break;
      }
      for (auto user : user->getUsers()) {
        usersQueue.push(user);
      }
    }
    return opAIsRelated;
  }

  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("VectorTransferReadToNPULowering: process op: \n");
    readOp.dump();
    if(!llvm::isa<MemRefType>(readOp.getSource().getType()))
      return failure();
    
    // get adaptor.getSource()'s addrspace.
    auto sourcePtrType =
        llvm::dyn_cast<LLVM::LLVMPointerType>(adaptor.getSource().getType());
    CHECK_NULLPTR(sourcePtrType);
    unsigned srcPtrAddrspace = sourcePtrType.getAddressSpace();
    llvm::errs() << "VectorTransferReadToNPULowering: "
                    "sourcePtrType->getAddressSpace(): "
                 << srcPtrAddrspace << "\n";

    
    // translate the readOp to npu.mov_out_to_ub
    // Create gep instruction.
    LLVM::GEPOp gepOp = rewriter.create<mlir::LLVM::GEPOp>(
        readOp.getLoc(), mlir::LLVM::LLVMPointerType::get(readOp.getContext(), srcPtrAddrspace),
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

    OpBuilder builder(readOp);

    /// readOp's offset is related with outmost scf.for's loop induction
    /// variable? If not(i.e. the `threads` in a vector need the same value), we
    /// can't vectorize the readOp.
    // get the outmost scf.for's loop induction variable.
    // Find all users() and user chains in the outermost scf.for InductionVar to
    // see if there is an offset for this readOp.
    scf::ForOp outMostForOp = getOutMostScfForOpOfOp(readOp);
    CHECK_NULLPTR(outMostForOp);
    auto outMostInductionVar = outMostForOp.getInductionVar();

    // Recursively search all users() and user chains of readOp to see if there
    // is inductionVar of outMostForOp.
    bool readOpIsRelated = opARelatedWithValueB(readOp, outMostInductionVar);

    // If the readOp should not be vectorized, i.e. the offset is not related
    // with thread_id(the `threads` in a vector access the same value), we
    // should use the same value. 
    // For this case, we translate the vectorized readOp to:
    //  1. npu.mov_out_to_ub or npu.mov_ub_to_ub_read
    //  2. load float from ub
    //  3. npu.movevf32
    // Create npu.mov_out_to_ub
    npu::MovOutToUBOp movOutToUBOp;
    npu::MovUBToUBReadOp movUBToUBReadOp;
    if(srcPtrAddrspace == 1) {
      movOutToUBOp = builder.create<mlir::npu::MovOutToUBOp>(
          readOp.getLoc(), vecValue.getType(), gepOp, numElements);
    } else if(srcPtrAddrspace == 6) {
      movUBToUBReadOp = builder.create<mlir::npu::MovUBToUBReadOp>(
          readOp.getLoc(), vecValue.getType(), gepOp, numElements);
    } else {
      ICT_ERROR("VectorTransferReadToNPULowering: sourcePtrType->getAddressSpace() is not 1 or 6\n");
      exit(-1);
    }
    

    if(!readOpIsRelated) {
      ICT_DEBUG("VectorTransferReadToNPULowering: readOp is not "
                "related with outMostInductionVar\n");
      // add `load` float from ub and `npu.movevf32`
      // 1. load float from ub
      npu::LoadF32Op loadF32Op;
      if(srcPtrAddrspace == 1) {
        loadF32Op = builder.create<mlir::npu::LoadF32Op>(
            readOp.getLoc(), vecValue.getType().getElementType(),
            movOutToUBOp.getRes());
      } else if(srcPtrAddrspace == 6) {
        loadF32Op = builder.create<mlir::npu::LoadF32Op>(
            readOp.getLoc(), vecValue.getType().getElementType(),
            movUBToUBReadOp.getRes());
      } else {
        ICT_ERROR("VectorTransferReadToNPULowering: "
                  "sourcePtrType->getAddressSpace() is not 1 or 6\n");
        exit(-1);
      }
      // 2. npu.movevf32
      npu::MOVEVF32Op moveVF32Op = builder.create<mlir::npu::MOVEVF32Op>(
          readOp.getLoc(), vecValue.getType(), loadF32Op.getRes(),
          rewriter.getI32IntegerAttr(numElements));
      rewriter.replaceOp(readOp, moveVF32Op);
    } else {
      if(srcPtrAddrspace == 1) {
        rewriter.replaceOp(readOp, movOutToUBOp);
      } else if(srcPtrAddrspace == 6) {
        rewriter.replaceOp(readOp, movUBToUBReadOp);
      } else {
        ICT_ERROR("VectorTransferReadToNPULowering: "
                  "sourcePtrType->getAddressSpace() is not 1 or 6\n");
        exit(-1);
      }
      // rewriter.replaceOp(readOp, movOutToUBOp);
    }
    return success();
  }
};

/****** The following is MemRef dialect convert to NPU dialect******/
struct MemRefAtomicRMWToNPULowering
    : public OpConversionPattern<memref::AtomicRMWOp> {
  using OpConversionPattern<memref::AtomicRMWOp>::OpConversionPattern;
  MemRefAtomicRMWToNPULowering(const LLVMTypeConverter &typeConverter,
                               MLIRContext *ctx)
      : OpConversionPattern<memref::AtomicRMWOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(memref::AtomicRMWOp atomicRMWOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("MemRefAtomicRMWToNPULowering: process op: \n");
    atomicRMWOp.dump();
    // Check if the atomicRMWOp is an addf operation.
    if (atomicRMWOp.getKind() != arith::AtomicRMWKind::addf) {
      ICT_ERROR(
          "MemRefAtomicRMWToNPULowering: atomicRMWOp kind is not addf!\n");
      exit(-1);
    }

    if (!llvm::isa<MemRefType>(atomicRMWOp.getMemref().getType())) {
      ICT_ERROR(
          "MemRefAtomicRMWToNPULowering: memref type is not a memref type\n");
      exit(-1);
    }

    // Create gep instruction.
    LLVM::GEPOp gepOp = rewriter.create<mlir::LLVM::GEPOp>(
        atomicRMWOp.getLoc(),
        mlir::LLVM::LLVMPointerType::get(atomicRMWOp.getContext(), 1),
        atomicRMWOp.getMemref().getType().getElementType(), adaptor.getMemref(),
        adaptor.getIndices());

    auto vectorValue = atomicRMWOp.getValue();
    if (!vectorValue.getType().isa<VectorType>()) {
      //ICT_ERROR(
      //    "MemRefAtomicRMWToNPULowering: vector type is not a vector type\n");
      //exit(-1);
      return failure();
    }

    auto vecType = llvm::dyn_cast_if_present<VectorType>(vectorValue.getType());
    CHECK_NULLPTR(vecType);
    if (vecType.getShape().size() != 1) {
      ICT_ERROR("MemRefAtomicRMWToNPULowering: vector shape is not 1\n");
      exit(-1);
    }

    auto numElements = vecType.getShape()[0];

    rewriter.create<mlir::npu::AtomicAddF32Op>(atomicRMWOp.getLoc(), gepOp,
                                               vectorValue, numElements);
    rewriter.eraseOp(atomicRMWOp);

    // Note: Here, we should use replaceOpWithNewOp. However, memref.atomic_rmw
    // produces 1 result, while npu.atomic_add_f32 has no result (due to Ascend
    // not supporting return values for atomic addition operations). Therefore,
    // we can't use this API. Of course, we could make npu.atomic_add_f32 return
    // 1 value by composing LLVM intrinsic IRs, such as set_atomic ->
    // mov.ub.to.out -> set_atomic -> mov.out.to.ub. However, there's currently
    // no need to implement this, so we'll simply use createOp and erase the old
    // atomicRMWOp.

    // rewriter.replaceOpWithNewOp<mlir::npu::AtomicAddF32Op>(
    //     atomicRMWOp, gepOp, vectorValue, numElements);
    return success();
  }
};

struct MemRefAllocaToNPULowering : public OpConversionPattern<memref::AllocaOp> {
  using OpConversionPattern<memref::AllocaOp>::OpConversionPattern;
  MemRefAllocaToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<memref::AllocaOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(memref::AllocaOp allocaOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("MemRefAllocaToNPULowering: process op: \n");
    allocaOp.dump();
    // check addrspace, if is not 5, ICT_ERROR.
    MemRefType memrefType = allocaOp.getType();
    CHECK_NULLPTR(memrefType);
    if(memrefType.getMemorySpaceAsInt() != 5) {
      ICT_ERROR("MemRefAllocaToNPULowering: memory space is not 5\n");
      exit(-1);
    } else {
      ICT_DEBUG("MemRefAllocaToNPULowering: memory space is 5\n");
    }
    
    /// create npu.alloca
    // // create memrefType
    // // Note: now, the layout of memrefType is empty.
    // auto npuMemRefType = MemRefType::get(memrefType.getShape(), memrefType.getElementType(), {}, 6);
    // // auto newAllocaOp = rewriter.replaceOpWithNewOp<mlir::npu::AllocaOp>(allocaOp, npuMemRefType);
    // auto newAllocaOp = rewriter.replaceOpWithNewOp<mlir::npu::AllocaOp>(allocaOp, npuMemRefType);

    // create llvm ptr: with addrspace 6.
    auto llvmPtrType = LLVM::LLVMPointerType::get(allocaOp.getContext(), 6);
    CHECK_NULLPTR(llvmPtrType);
    // get numElements
    // If the allocaOp's size is not multiple of 32(bytes), we should round up
    // it. For Example: 1 -> 32, 16 -> 32, 33 -> 64, and so on.
    unsigned numElements = memrefType.getNumElements();
    if (numElements % 32 != 0) {
      numElements = (numElements / 32 + 1) * 32;
    }

    auto newAllocaOp = rewriter.replaceOpWithNewOp<npu::AllocaOp>(
        allocaOp, llvmPtrType, rewriter.getI32IntegerAttr(numElements));

    CHECK_NULLPTR(newAllocaOp);

    llvm::errs() << "MemRefAllocaToNPULowering: newAllocaOp: \n";
    newAllocaOp.dump();

    llvm::errs() << "MemRefAllocaToNPULowering: old allocaOp: \n";
    allocaOp.dump();

    // print the allocaOp's module.
    auto module = allocaOp->getParentOfType<ModuleOp>();
    CHECK_NULLPTR(module);
    llvm::errs() << "MemRefAllocaToNPULowering: module: \n";
    module.dump();
    llvm::errs() << "MemRefAllocaToNPULowering: module: end\n";

    return success();
  }
};
    

// TODO: Mov `VectorBroadcastToNPULowering` to above Vector dialect segment.
struct VectorBroadcastToNPULowering
    : public OpConversionPattern<vector::BroadcastOp> {
  using OpConversionPattern<vector::BroadcastOp>::OpConversionPattern;
  VectorBroadcastToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<vector::BroadcastOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(vector::BroadcastOp broadcastOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("VectorBroadcastToNPULowering: process op: \n");
    broadcastOp.dump();
    auto sourceValue = broadcastOp.getSource();
    auto resVectorValue = broadcastOp.getVector();
    auto resVectorType = resVectorValue.getType();
    auto resVectorTypePtr = llvm::dyn_cast_if_present<VectorType>(resVectorType);
    if (!resVectorTypePtr) return success();
    if(resVectorTypePtr.getShape().size() != 1) {
      ICT_ERROR("VectorBroadcastToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = resVectorTypePtr.getShape()[0];
    // check the sourceValue's type, if is float, use npu.movevf32.
    auto sourceType = sourceValue.getType();
    if (sourceType.isa<FloatType>()) {
      rewriter.replaceOpWithNewOp<npu::MOVEVF32Op>(
        broadcastOp, resVectorTypePtr, sourceValue, rewriter.getI32IntegerAttr(numElements));
    } else if(sourceType.isa<IntegerType>()) {
      // check sourceType's bitwidth, if is 32, use npu.movevi32.
      auto sourceIntType = sourceType.dyn_cast<IntegerType>();
      if ((sourceIntType.isSigned() || sourceIntType.isSignless()) &&
          sourceIntType.getWidth() == 32) {
        rewriter.replaceOpWithNewOp<npu::BroadCastI32Op>(
            broadcastOp, resVectorTypePtr, sourceValue,
            rewriter.getI32IntegerAttr(numElements));
      } else {
        ICT_ERROR("VectorBroadcastToNPULowering: sourceValue is Integer, but not i32!\n");
        exit(-1);
      }
    } else {
      ICT_ERROR("VectorBroadcastToNPULowering: sourceValue's type is not float or integer\n");
      exit(-1);
    }
    

    return success();
  }
};


/****** The following is Arith dialect convert to NPU dialect******/

// Which ops can use this template class? Those that meet these conditions:
//    1. The ***NPU dialect*** has corresponding vector binary instruction, can
//    replace directly.
//    2. The scalar unit has corresponding binary instruction, can be lowered
//    automatically by MLIR's builtin passes.
// Such as: arith.addf, arith.subf, arith.mulf, arith.divf;
// The other binary instructions should translate separately, such as:
// arith.maxnumf(there is no Ascend scalar unit instruction directly support).
template <typename SourceOp, typename TargetOp>
struct ArithBinaryOpToNPULowering : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;
  // ArithBinaryOpToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
  //   : OpConversionPattern<SourceOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(SourceOp binaryOp, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("ArithBinaryOpToNPULowering: process op: \n");
    binaryOp.dump();
    auto lhsValue = binaryOp.getLhs();
    auto rhsValue = binaryOp.getRhs();
    auto lhsType = lhsValue.getType();
    auto rhsType = rhsValue.getType();
    auto lhsVecType = llvm::dyn_cast_if_present<VectorType>(lhsType);
    auto rhsVecType = llvm::dyn_cast_if_present<VectorType>(rhsType);
    if (!lhsVecType || !rhsVecType) return failure();
    
    if(lhsVecType.getShape().size() != 1 || rhsVecType.getShape().size() != 1) {
      ICT_ERROR("ArithBinaryOpToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    if(lhsVecType.getShape()[0] > 1) {
      // operation's operand are both vector value.
      // generate vectorized instructions such as npu.vadd_f32
      if(lhsVecType.getShape().size() != 1 || rhsVecType.getShape().size() != 1) {
        ICT_ERROR("ArithBinaryOpToNPULowering: vector shape size is not 1\n");
        exit(-1);
      }
      if(lhsVecType.getShape()[0] < 8) {
        // For npu, the vector size should be at least 8.
        ICT_ERROR("ArithBinaryOpToNPULowering: vector shape size is less than 8\n");
        exit(-1);
      }
      auto numElements = lhsVecType.getShape()[0];
      rewriter.replaceOpWithNewOp<TargetOp>(
          binaryOp, lhsValue, rhsValue, rewriter.getI32IntegerAttr(numElements));
      return success();
    } else {
      // The scalar process is not implemented here. It use the mlir's lowering path.
      ICT_ERROR("ArithBinaryOpToNPULowering: lhsVecType.getShape()[0] <= 1, check it.\n");
      exit(-1);
    }
  }
};

// Scalar unit support add, sub, mul, div, so these 4 operations can use the template.
// Scalar unit do not support maxnum, so maxnum should be processed separately.
using ArithAddFToNPULowering = ArithBinaryOpToNPULowering<arith::AddFOp, npu::VAddF32Op>;
using ArithAddI32ToNPULowering = ArithBinaryOpToNPULowering<arith::AddIOp, npu::VAddI32Op>;
using ArithSubFToNPULowering = ArithBinaryOpToNPULowering<arith::SubFOp, npu::VSubF32Op>;
using ArithMulFToNPULowering = ArithBinaryOpToNPULowering<arith::MulFOp, npu::VMulF32Op>;
using ArithDivFToNPULowering = ArithBinaryOpToNPULowering<arith::DivFOp, npu::VDivF32Op>;
using ArithDivSI32ToNPULowering = ArithBinaryOpToNPULowering<arith::DivSIOp, npu::VDivI32Op>;


struct ArithMaxNumFToNPULowering : public OpConversionPattern<arith::MaxNumFOp> {
  using OpConversionPattern<arith::MaxNumFOp>::OpConversionPattern;
  // ArithBinaryOpToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
  //   : OpConversionPattern<SourceOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(arith::MaxNumFOp maxNumFOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("ArithMaxNumFToNPULowering: process op: \n");
    maxNumFOp.dump();
    auto lhsValue = adaptor.getLhs();
    auto rhsValue = adaptor.getRhs();
    auto lhsType = lhsValue.getType();
    auto rhsType = rhsValue.getType();
    auto lhsVecType = llvm::dyn_cast_if_present<VectorType>(lhsType);
    auto rhsVecType = llvm::dyn_cast_if_present<VectorType>(rhsType);
    if (!lhsVecType || !rhsVecType) {
      // scalar mode. arith.maxnumf -> llvm.fcmp + select
      if(lhsType != rhsType) {
        ICT_ERROR("ArithMaxNumFToNPULowering: scalar mode, but lhsType != rhsType\n");
        exit(-1);
      }
      auto loc = maxNumFOp.getLoc();
      auto fcmpOp = rewriter.create<LLVM::FCmpOp>(
          loc, LLVM::FCmpPredicate::ogt, lhsValue, rhsValue);
      auto selectOp = rewriter.create<LLVM::SelectOp>(loc, fcmpOp, lhsValue, rhsValue);
      rewriter.replaceOp(maxNumFOp, selectOp);
      return success();
    }
    // Normally vector mode.
    
    if(lhsVecType.getShape().size() != 1 || rhsVecType.getShape().size() != 1) {
      ICT_ERROR("ArithMaxNumFToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    if(lhsVecType.getShape()[0] > 1) {
      // operation's operand are both vector value.
      // generate vectorized instructions such as npu.vadd_f32
      if(lhsVecType.getShape()[0] < 8) {
        // For npu, the vector size should be at least 8.
        ICT_ERROR("ArithMaxNumFToNPULowering: vector shape size is less than 8\n");
        exit(-1);
      }
      auto numElements = lhsVecType.getShape()[0];
      rewriter.replaceOpWithNewOp<npu::VMaxF32Op>(
          maxNumFOp, lhsValue, rhsValue, rewriter.getI32IntegerAttr(numElements));
      return success();
    } else {
      ICT_ERROR("ArithMaxNumFToNPULowering: lhsVecType.getShape()[0] <= 1, check it.\n");
      exit(-1);
    }
  }
};

struct ArithCmpiToNPULowering : public OpConversionPattern<arith::CmpIOp> {
  using OpConversionPattern<arith::CmpIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::CmpIOp cmpiOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("ArithCmpiToNPULowering: process op: \n");
    cmpiOp.dump();
    auto lhsValue = adaptor.getLhs();
    auto rhsValue = adaptor.getRhs();
    auto lhsType = lhsValue.getType();
    auto rhsType = rhsValue.getType();
    auto lhsVecType = llvm::dyn_cast_if_present<VectorType>(lhsType);
    auto rhsVecType = llvm::dyn_cast_if_present<VectorType>(rhsType);
    // 如果不是vector类型, 不处理, 其会被mlir的lowering path处理, 生成标量指令
    if (!lhsVecType || !rhsVecType)
      return failure();
    // vector size check.
    if (lhsVecType.getShape().size() != 1 ||
        rhsVecType.getShape().size() != 1) {
      ICT_ERROR("ArithCmpiToNPULowering: vector shape size != 1\n");
      exit(-1);
    }
    auto vectorSize = lhsVecType.getShape()[0];
    if(vectorSize < 8) {
      ICT_ERROR("ArithCmpiToNPULowering: vector shape size is less than 8, check it.\n");
      exit(-1);
    }

    auto vectorI1Type = VectorType::get({vectorSize}, rewriter.getI1Type());
    // operation's operand are both vector value.
    if(cmpiOp.getPredicate() == arith::CmpIPredicate::eq) {
      // generate vectorized instructions such as npu.vadd_f32
      // get vector<i1> type
      rewriter.replaceOpWithNewOp<npu::VCmpI32Op>(
          cmpiOp, vectorI1Type, npu::NPUCmpIPredicate::eq, lhsValue, rhsValue);
      return success();
    }
    switch (cmpiOp.getPredicate()) {
      case arith::CmpIPredicate::eq:
        rewriter.replaceOpWithNewOp<npu::VCmpI32Op>(
            cmpiOp, vectorI1Type, npu::NPUCmpIPredicate::eq, lhsValue, rhsValue);
        break;
      }
  }
};

struct ArithConstantToNPULowering
    : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp constantOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    // if result is not vector type, return failure.
    if (!llvm::dyn_cast_if_present<VectorType>(constantOp.getType())) {
      ICT_DEBUG("ArithConstantToNPULowering: do not process op: ");
      constantOp.dump();
      llvm::errs() << "\n";
      return failure();
    }
    ICT_DEBUG("ArithConstantToNPULowering: process op: ");
    constantOp.dump();
    llvm::errs() << "\n";
    // get constantOp's result vector type and length.
    auto resVecType = constantOp.getType().dyn_cast<VectorType>();
    if (resVecType == nullptr) {
      ICT_ERROR("ArithConstantToNPULowering: result type is not vector type\n");
      exit(-1);
    }
    if (resVecType.getShape().size() != 1) {
      ICT_ERROR("ArithConstantToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = resVecType.getShape()[0];

    auto arrayAttr = constantOp.getValue();

    if (DenseElementsAttr valueAttr = arrayAttr.dyn_cast<DenseElementsAttr>()) {
      if (valueAttr.isSplat()) {
        // Scalar to vector constant.
        Type elementType = valueAttr.getElementType();

        auto elementIntType = llvm::dyn_cast<IntegerType>(elementType);
        if (elementIntType && (elementIntType.getWidth() == 32)) {
          auto i32constantValue = valueAttr.getSplatValue<int32_t>();
          rewriter.replaceOpWithNewOp<npu::ConstantI32ScalarVectorOp>(
              constantOp, resVecType, i32constantValue, numElements);
        } else if (isa<FloatType>(elementType)) {
          auto f32constantValue = valueAttr.getSplatValue<APFloat>();
          rewriter.replaceOpWithNewOp<npu::ConstantF32ScalarVectorOp>(
              constantOp, resVecType, f32constantValue, numElements);
        } else {
          ICT_ERROR("ArithConstantToNPULowering: element type is not i32 or "
                    "f32, now do not support it, check it!\n");
          exit(-1);
        }
      } else {
        // Vector constant.
        Type elementType = valueAttr.getElementType();
        auto elementIntType = llvm::dyn_cast<IntegerType>(elementType);
        if (elementIntType && elementIntType.getWidth() == 32) {
          rewriter.replaceOpWithNewOp<npu::ConstantI32VectorOp>(
              constantOp, resVecType, arrayAttr);
        } else if (isa<FloatType>(elementType)) {
          rewriter.replaceOpWithNewOp<npu::ConstantF32VectorOp>(
              constantOp, resVecType, arrayAttr);
        } else {
          ICT_ERROR("ArithConstantToNPULowering: element type is not i32 or "
                    "f32, now do not support it, check it!\n");
          exit(-1);
        }
      }
    } else {
      ICT_ERROR("ArithConstantToNPULowering: constantValue is not "
                "DenseElementsAttr\n");
      exit(-1);
    }
    return success();
  }
};

// TODO: About Whether to vectorize and the degree of vectorization(vectorize to
// vadd_f32, or vadds_f32, here can be optimized, such as following codes.)
// The reson why we don't use the following codes is that we can optimiza the
// whole logic later. Now use a rough vectorization strategy: using npu.vadd_f32
// or llvm::fadd.
// In fact, we can use vector-scalar instructions in some cases, such as
// npu::VAddSF32Op.
// But the above is later optimization, now we do not consider it temporarily.

// Which ops can use this template class? Those that meet these conditions:
//    1. The ***NPU dialect*** has corresponding vector unary instruction, can
//    replace directly.
//    2. The scalar unit has **not** corresponding unary instruction, need
//    broadcast to vector -> vector unit process -> load to scalar.
// Such as: math.exp, math.tanh
// The other unary instructions should translate separately, such as:
// math.sqrt(there is Ascend scalar instruction for sqrt).
template <typename SourceOp, typename TargetOp>
struct ArithUnaryOpToNPULowering : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;
  ArithUnaryOpToNPULowering(const LLVMTypeConverter &typeConverter,
                            MLIRContext *ctx)
      : OpConversionPattern<SourceOp>(typeConverter, ctx) {}
  LogicalResult
  matchAndRewrite(SourceOp unaryOp, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("ArithUnaryOpToNPULowering: process op: \n");
    unaryOp.dump();
    // QUESTION: Here should use adaptor.getOperand() or unaryOp.getOperand()?
    auto operandValue = unaryOp.getOperand();
    auto operandType = operandValue.getType();
    auto operandVecType = llvm::dyn_cast_if_present<VectorType>(operandType);
    if (!operandVecType) {
      ICT_DEBUG("ArithUnaryOpToNPULowering: met scalar unary op, need vector help process.\n");
      // using vector unit to help processing scalar unary op.
      // For example:
      //    a = math.exp(b);
      // ->
      //    b_ub = npu.movevf32(b);
      //    a_ub = npu.vexp_f32(b_ub);
      //    a = npu.loadf32 a_ub[0];
      Location loc = unaryOp.getLoc();
      // Using least vector size: 8.
      Type vectorType = VectorType::get({8}, operandType);
      auto movevF32Op = rewriter.create<mlir::npu::MOVEVF32Op>(
          loc, vectorType, operandValue, rewriter.getI32IntegerAttr(8));
      auto vecComputeOp = rewriter.create<TargetOp>(
          loc, movevF32Op.getRes(), rewriter.getI32IntegerAttr(8));
      auto scalar = rewriter.create<mlir::npu::LoadF32Op>(
          loc, operandType, vecComputeOp.getRes());
      rewriter.replaceOp(unaryOp, scalar);
      return success();
    }

    // Normally process vector unary op.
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
// using MathRsqrtToNPULowering = ArithUnaryOpToNPULowering<math::RsqrtOp, npu::VRsqrtF32Op>;

// For math.rsqrt 's scalar mode, we choose to use llvm.sqrt and llvm.fdiv, i.e.
// use scalar unit compute sqrt, then div(1.0, sqrt_result), because this is
// more accurate(than using vector unit to compute rsqrt directly). So we
// process it separately, not using the template
// class(ArithUnaryOpToNPULowering).
struct MathRsqrtToNPULowering : public OpConversionPattern<math::RsqrtOp> {
  using OpConversionPattern<math::RsqrtOp>::OpConversionPattern;
  MathRsqrtToNPULowering(const LLVMTypeConverter &typeConverter,
                            MLIRContext *ctx)
      : OpConversionPattern<math::RsqrtOp>(typeConverter, ctx) {}
  LogicalResult
  matchAndRewrite(math::RsqrtOp rsqrtOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("MathRsqrtToNPULowering: process op: \n");
    rsqrtOp.dump();
    // QUESTION: Here should use adaptor.getOperand() or rsqrtOp.getOperand()?
    auto operandValue = rsqrtOp.getOperand();
    auto operandType = operandValue.getType();
    auto operandVecType = llvm::dyn_cast_if_present<VectorType>(operandType);
    // using scalar mode.
    if (!operandVecType) {
      ICT_DEBUG("MathRsqrtToNPULowering: met scalar rsqrt op, need vector help process.\n");
      // processing scalar rsqrt op. i.e.:
      //    a = math.rsqrt(b);
      // ->
      //    c = llvm.sqrt(b);
      //    a = divf(1.0, c);
      Location loc = rsqrtOp.getLoc();
      auto llvmSqrtF32Op =
          rewriter.create<mlir::LLVM::SqrtOp>(loc, operandType, operandValue);
      auto oneValue = rewriter.create<mlir::LLVM::ConstantOp>(
          loc, rewriter.getF32Type(), rewriter.getF32FloatAttr(1.0));
      auto divfOp = rewriter.create<mlir::LLVM::FDivOp>(
          loc, rewriter.getF32Type(), oneValue, llvmSqrtF32Op);
      rewriter.replaceOp(rsqrtOp, divfOp);
      return success();
    }

    // Normally process vector unary op.
    if (operandVecType.getShape().size() != 1) {
      ICT_ERROR("MathRsqrtToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = operandVecType.getShape()[0];
    rewriter.replaceOpWithNewOp<npu::VRsqrtF32Op>(
        rsqrtOp, operandValue, rewriter.getI32IntegerAttr(numElements));
    return success();
  }
};

struct MathSqrtToNPULowering : public OpConversionPattern<math::SqrtOp> {
  using OpConversionPattern<math::SqrtOp>::OpConversionPattern;
  MathSqrtToNPULowering(const LLVMTypeConverter &typeConverter,
                            MLIRContext *ctx)
      : OpConversionPattern<math::SqrtOp>(typeConverter, ctx) {}
  LogicalResult
  matchAndRewrite(math::SqrtOp sqrtOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("MathSqrtToNPULowering: process op: \n");
    sqrtOp.dump();
    // QUESTION: Here should use adaptor.getOperand() or sqrtOp.getOperand()?
    auto operandValue = sqrtOp.getOperand();
    auto operandType = operandValue.getType();
    auto operandVecType = llvm::dyn_cast_if_present<VectorType>(operandType);
    // using scalar mode.
    if (!operandVecType) {
      ICT_DEBUG("MathSqrtToNPULowering: met scalar sqrt op, scalar unit can process it.\n");
      // scalar unit has sqrt_f32 instruction, so using llvm.intr.sqrt.f32 is OK.
      //    a = math.sqrt(b);
      // ->
      //    b = llvm.intr.sqrt.f32(b);
      Location loc = sqrtOp.getLoc();
      auto llvmSqrtF32Op =
          rewriter.create<mlir::LLVM::SqrtOp>(loc, operandType, operandValue);
      rewriter.replaceOp(sqrtOp, llvmSqrtF32Op);
      return success();
    }

    // Normally process vector unary op.
    if (operandVecType.getShape().size() != 1) {
      ICT_ERROR("MathSqrtToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = operandVecType.getShape()[0];
    rewriter.replaceOpWithNewOp<npu::VSqrtF32Op>(
        sqrtOp, operandValue, rewriter.getI32IntegerAttr(numElements));
    return success();
  }
};


/****** The following is GPU dialect convert to NPU dialect******/
struct GPUBlockIdToNPULowering : public OpConversionPattern<gpu::BlockIdOp> {
  using OpConversionPattern<gpu::BlockIdOp>::OpConversionPattern;
  GPUBlockIdToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<gpu::BlockIdOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(gpu::BlockIdOp blockIdOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("GPUBlockIdToNPULowering: process op: \n");
    blockIdOp.dump();
    if(blockIdOp.getDimension() != gpu::Dimension::x) {
      ICT_ERROR("GPUBlockIdToNPULowering: block id dimension is not x\n");
      exit(-1);
    }
    rewriter.replaceOpWithNewOp<npu::BlockIdOp>(blockIdOp, rewriter.getI64Type());
    return success();
  }
};

// NOTE:: This function only processes vector transfer ops(i.e. read data from
// global memory or write data to global memory). Because the typeConverter will
// convert MemRef type to llvm.ptr with addrspace 1.
void mlir::populateVectorToNPUPatterns(RewritePatternSet &patterns,
                                        MLIRContext &ctx, const LLVMTypeConverter &typeConverter) {
  patterns.add<MemRefAllocaToNPULowering,
               VectorTransferReadToNPULowering,
               VectorTransferWriteToNPULowering,
               VectorBroadcastToNPULowering,
               ArithAddFToNPULowering, 
               ArithAddI32ToNPULowering,
               ArithSubFToNPULowering,
               ArithMulFToNPULowering,
               ArithDivFToNPULowering,
               ArithDivSI32ToNPULowering,
               ArithMaxNumFToNPULowering,
               ArithCmpiToNPULowering,
               ArithConstantToNPULowering,
               MathExpToNPULowering,
               MathTanhToNPULowering,
               MathRsqrtToNPULowering,
               MathSqrtToNPULowering,
               GPUBlockIdToNPULowering,
               MemRefAtomicRMWToNPULowering
              >(typeConverter, &ctx);
}
