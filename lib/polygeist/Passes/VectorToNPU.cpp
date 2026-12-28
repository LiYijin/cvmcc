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
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/Support/Debug.h"
#include "NPU/MyDebug.h"

#include <queue>

#define DEBUG_TYPE "vector-to-npu"

using namespace mlir;

/****** The following is Vector dialect convert to NPU dialect******/
struct VectorTransferWriteToNPULowering
    : public OpConversionPattern<vector::TransferWriteOp> {

  using OpConversionPattern<vector::TransferWriteOp>::OpConversionPattern;
  VectorTransferWriteToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<vector::TransferWriteOp>(typeConverter, ctx) {}

  LogicalResult matchAndRewrite(vector::TransferWriteOp writeOp,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("VectorTransferWriteToNPULowering: process op: \n");
    ICT_DEBUG(*writeOp.getOperation());
    if(!llvm::isa<MemRefType>(writeOp.getSource().getType())) {
      ICT_ERROR("VectorTransferWriteToNPULowering: source type is not a memref type");
      exit(-1);
    }
    
    // get adaptor.getSource()'s addrspace.
    auto sourcePtrType = llvm::dyn_cast<LLVM::LLVMPointerType>(adaptor.getSource().getType());
    CHECK_NULLPTR(sourcePtrType);
    unsigned srcPtrAddrspace = sourcePtrType.getAddressSpace();
    LLVM_DEBUG(llvm::errs() << "VectorTransferWriteToNPULowering: "
                    "sourcePtrType->getAddressSpace(): "
                    << srcPtrAddrspace << "\n");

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

    if (srcPtrAddrspace == 0) {
      // If the source pointer's addrspace is 0, we should use npu.mov_ub_to_out
      // to move the data from UB to global memory.
      rewriter.replaceOpWithNewOp<mlir::npu::MovUBToOutOp>(
          writeOp, gepOp, vecValue, numElements);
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
    if (!forOp) return nullptr;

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
    ICT_DEBUG(*readOp.getOperation());
    if(!llvm::isa<MemRefType>(readOp.getSource().getType()))
      return failure();
    
    // get adaptor.getSource()'s addrspace.
    auto sourcePtrType =
        llvm::dyn_cast<LLVM::LLVMPointerType>(adaptor.getSource().getType());
    CHECK_NULLPTR(sourcePtrType);
    unsigned srcPtrAddrspace = sourcePtrType.getAddressSpace();
    LLVM_DEBUG(llvm::errs() << "VectorTransferReadToNPULowering: "
                    "sourcePtrType->getAddressSpace(): "
                    << srcPtrAddrspace << "\n");

    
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
    
    if (!outMostForOp) {
      if (srcPtrAddrspace == 0) {
        rewriter.replaceOpWithNewOp<mlir::npu::MovOutToUBOp>(
          readOp, vecValue.getType(), gepOp, numElements);
        return success();
      }
      assert(srcPtrAddrspace == 6);
      rewriter.replaceOpWithNewOp<mlir::npu::MovUBToUBReadOp>(
        readOp, vecValue.getType(), gepOp, numElements);
      return success();
    }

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
    if(srcPtrAddrspace == 0) {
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
      if(srcPtrAddrspace == 0) {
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
      if(srcPtrAddrspace == 0) {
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
    ICT_DEBUG(*atomicRMWOp.getOperation());
    // Preserve scalar integer atomics for the BANG scalar overload. Unlike
    // a reduction, its caller may also consume the previous value.
    if (atomicRMWOp.getKind() == arith::AtomicRMWKind::addi &&
        atomicRMWOp.getValue().getType().isInteger(32))
      return failure();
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

    auto memrefType = atomicRMWOp.getMemRefType();
    auto llvmPtrType = getTypeConverter()->convertType(memrefType);
    
    // Create gep instruction.
    LLVM::GEPOp gepOp = rewriter.create<mlir::LLVM::GEPOp>(
        atomicRMWOp.getLoc(), llvmPtrType,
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
    if (memrefType.hasStaticShape() && memrefType.getNumElements() == 1) {
      // Atomic reduce into a scalar.
      
      // Reduce the `vectorValue` into a scalar value.
      auto reduceOp = rewriter.create<mlir::npu::VReduceF32Op>(atomicRMWOp.getLoc(),
            vecType.getElementType(), vectorValue, numElements, "sum");

      if (memrefType.getMemorySpaceAsInt() == 5) {
        // If the memref is on __nram__, just replace the atomic reduction op
        // into a normal add op, because all threads in a CUDA CTA are fused 
        // as one thread in BANG.
  
        // Store the result of recution op into dstAddr.
        rewriter.create<mlir::LLVM::StoreOp>(atomicRMWOp.getLoc(), reduceOp, gepOp);
        // Remove a original atomic rmw op.
        rewriter.eraseOp(atomicRMWOp);
        return success();
      }

      assert(memrefType.getMemorySpaceAsInt() == 0);
      // Do inside vector reduction, and then atomic add the scalar result into the dstAddr.
      vectorValue = rewriter.create<mlir::npu::MOVEVF32Op>(
            atomicRMWOp.getLoc(), VectorType::get(ArrayRef<int64_t>{1}, vecType.getElementType()),
            reduceOp, 1);
      numElements = 1;
    }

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
    ICT_DEBUG(*allocaOp.getOperation());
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
    // Aggregate arguments spilled to NRAM include ABI padding.
    DataLayout layout(allocaOp->getParentOfType<ModuleOp>());
    // The BANG ABI represents memrefs as bare pointers, including spills
    // of a pointer selected by control flow.
    Type element = memrefType.getElementType();
    if (isa<MemRefType>(element))
      element = LLVM::LLVMPointerType::get(allocaOp.getContext());
    if (auto st = dyn_cast<LLVM::LLVMStructType>(element)) {
      if (llvm::any_of(st.getBody(), [](Type t) { return isa<MemRefType>(t); }))
        return allocaOp.emitError("aggregate containing unlowered memrefs");
    }
    unsigned numElements = memrefType.getNumElements() * layout.getTypeSize(element);
    if (numElements % 32 != 0) {
      numElements = (numElements / 32 + 1) * 32;
    }

    auto newAllocaOp = rewriter.replaceOpWithNewOp<npu::AllocaOp>(
        allocaOp, llvmPtrType, rewriter.getI32IntegerAttr(numElements));

    CHECK_NULLPTR(newAllocaOp);

    ICT_DEBUG("MemRefAllocaToNPULowering: newAllocaOp: \n");
    ICT_DEBUG(*newAllocaOp.getOperation());

    ICT_DEBUG("MemRefAllocaToNPULowering: old allocaOp: \n");
    ICT_DEBUG(*allocaOp.getOperation());

    // print the allocaOp's module.
    auto module = allocaOp->getParentOfType<ModuleOp>();
    CHECK_NULLPTR(module);

    ICT_DEBUG("MemRefAllocaToNPULowering: module: \n");
    ICT_DEBUG(*module.getOperation());
    ICT_DEBUG("MemRefAllocaToNPULowering: module: end\n");

    return success();
  }
};
    

// TODO: Mov `vectorBroadcastToNPULowering` to above Vector dialect segment.
struct vectorBroadcastToNPULowering
    : public OpConversionPattern<vector::BroadcastOp> {
  using OpConversionPattern<vector::BroadcastOp>::OpConversionPattern;
  vectorBroadcastToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<vector::BroadcastOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(vector::BroadcastOp broadcastOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("vectorBroadcastToNPULowering: process op: \n");
    ICT_DEBUG(*broadcastOp.getOperation());

    auto sourceValue = broadcastOp.getSource();
    auto resVectorValue = broadcastOp.getVector();
    auto resVectorType = resVectorValue.getType();
    auto resVectorTypePtr = llvm::dyn_cast_if_present<VectorType>(resVectorType);
    if (!resVectorTypePtr) return success();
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
    ICT_DEBUG(*binaryOp.getOperation());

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
using ArithSubFToNPULowering = ArithBinaryOpToNPULowering<arith::SubFOp, npu::VSubF32Op>;
using ArithMulFToNPULowering = ArithBinaryOpToNPULowering<arith::MulFOp, npu::VMulF32Op>;
using ArithDivFToNPULowering = ArithBinaryOpToNPULowering<arith::DivFOp, npu::VDivF32Op>;


struct ArithMaxNumFToNPULowering : public OpConversionPattern<arith::MaxNumFOp> {
  using OpConversionPattern<arith::MaxNumFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::MaxNumFOp maxNumFOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("ArithMaxNumFToNPULowering: process op: \n");
    ICT_DEBUG(*maxNumFOp.getOperation());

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
      if(lhsVecType.getShape().size() != 1 || rhsVecType.getShape().size() != 1) {
        ICT_ERROR("ArithMaxNumFToNPULowering: vector shape size is not 1\n");
        exit(-1);
      }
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

struct ArithMinNumFToNPULowering : public OpConversionPattern<arith::MinNumFOp> {
  using OpConversionPattern<arith::MinNumFOp>::OpConversionPattern;
  // ArithBinaryOpToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
  //   : OpConversionPattern<SourceOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(arith::MinNumFOp minNumFOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("ArithMinNumFToNPULowering: process op: \n");
    ICT_DEBUG(*minNumFOp.getOperation());

    auto lhsValue = adaptor.getLhs();
    auto rhsValue = adaptor.getRhs();
    auto lhsType = lhsValue.getType();
    auto rhsType = rhsValue.getType();
    auto lhsVecType = llvm::dyn_cast_if_present<VectorType>(lhsType);
    auto rhsVecType = llvm::dyn_cast_if_present<VectorType>(rhsType);
    if (!lhsVecType || !rhsVecType) {
      // scalar mode. arith.maxnumf -> llvm.fcmp + select
      if(lhsType != rhsType) {
        ICT_ERROR("ArithMinNumFToNPULowering: scalar mode, but lhsType != rhsType\n");
        exit(-1);
      }
      auto loc = minNumFOp.getLoc();
      auto fcmpOp = rewriter.create<LLVM::FCmpOp>(
          loc, LLVM::FCmpPredicate::ogt, lhsValue, rhsValue);
      auto selectOp = rewriter.create<LLVM::SelectOp>(loc, fcmpOp, lhsValue, rhsValue);
      rewriter.replaceOp(minNumFOp, selectOp);
      return success();
    }
    // Normally vector mode.
    
    if(lhsVecType.getShape().size() != 1 || rhsVecType.getShape().size() != 1) {
      ICT_ERROR("ArithMinNumFToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    if(lhsVecType.getShape()[0] > 1) {
      // operation's operand are both vector value.
      // generate vectorized instructions such as npu.vadd_f32
      if(lhsVecType.getShape().size() != 1 || rhsVecType.getShape().size() != 1) {
        ICT_ERROR("ArithMinNumFToNPULowering: vector shape size is not 1\n");
        exit(-1);
      }
      if(lhsVecType.getShape()[0] < 8) {
        // For npu, the vector size should be at least 8.
        ICT_ERROR("ArithMinNumFToNPULowering: vector shape size is less than 8\n");
        exit(-1);
      }
      auto numElements = lhsVecType.getShape()[0];
      rewriter.replaceOpWithNewOp<npu::VMinF32Op>(
          minNumFOp, lhsValue, rhsValue, rewriter.getI32IntegerAttr(numElements));
      return success();
    } else {
      ICT_ERROR("ArithMinNumFToNPULowering: lhsVecType.getShape()[0] <= 1, check it.\n");
      exit(-1);
    }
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
struct MathUnaryOpToNPULowering : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;
  MathUnaryOpToNPULowering(const LLVMTypeConverter &typeConverter,
                            MLIRContext *ctx)
      : OpConversionPattern<SourceOp>(typeConverter, ctx) {}
  LogicalResult
  matchAndRewrite(SourceOp unaryOp, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("MathUnaryOpToNPULowering: process op: \n");
    ICT_DEBUG(*unaryOp.getOperation());

    // QUESTION: Here should use adaptor.getOperand() or unaryOp.getOperand()?
    auto operandValue = unaryOp.getOperand();
    auto operandType = operandValue.getType();
    auto operandVecType = llvm::dyn_cast_if_present<VectorType>(operandType);
    if (!operandVecType) {
      return failure();
    }

    // Normally process vector unary op.
    if (operandVecType.getShape().size() != 1) {
      ICT_ERROR("MathUnaryOpToNPULowering: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = operandVecType.getShape()[0];
    rewriter.replaceOpWithNewOp<TargetOp>(
        unaryOp, operandVecType, operandValue, numElements);
    return success();
  }
};

using MathExpToNPULowering = MathUnaryOpToNPULowering<math::ExpOp, npu::VExpF32Op>;
using MathTanhToNPULowering = MathUnaryOpToNPULowering<math::TanhOp, npu::VTanhF32Op>;
using MathRsqrtToNPULowering = MathUnaryOpToNPULowering<math::RsqrtOp, npu::VRsqrtF32Op>;
using MathSqrtToNPULowering = MathUnaryOpToNPULowering<math::SqrtOp, npu::VSqrtF32Op>;
using MathLogToNPULowering = MathUnaryOpToNPULowering<math::LogOp, npu::VLogF32Op>;
using MathAbsToNPULowering = MathUnaryOpToNPULowering<math::AbsFOp, npu::VAbsF32Op>;
using MathGeluToNPULowering = MathUnaryOpToNPULowering<npu::GeluOp, npu::VGeluF32Op>;
using MathSigmoidToNPULowering = MathUnaryOpToNPULowering<npu::SigmoidOp, npu::VSigmoidF32Op>;

/****** The following is GPU dialect convert to NPU dialect******/
struct GPUBlockIdToNPULowering : public OpConversionPattern<gpu::BlockIdOp> {
  using OpConversionPattern<gpu::BlockIdOp>::OpConversionPattern;
  GPUBlockIdToNPULowering(const LLVMTypeConverter &typeConverter, MLIRContext *ctx)
    : OpConversionPattern<gpu::BlockIdOp>(typeConverter, ctx) {}

  LogicalResult
  matchAndRewrite(gpu::BlockIdOp blockIdOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("GPUBlockIdToNPULowering: process op: \n");
    ICT_DEBUG(*blockIdOp.getOperation());
    auto dimension = blockIdOp.getDimension();
    rewriter.replaceOpWithNewOp<npu::BlockIdOp>(blockIdOp,
        rewriter.getI64Type(), gpu::stringifyDimension(dimension).upper());
    return success();
  }
};

template <typename CastLikeOp>
struct CastLikeOpToEmitCLowering : public OpConversionPattern<CastLikeOp> {
  using OpConversionPattern<CastLikeOp>::OpConversionPattern;
  using OpAdaptor = typename CastLikeOp::Adaptor;
  using OpConversionPattern<CastLikeOp>::getTypeConverter;

  LogicalResult
  matchAndRewrite(CastLikeOp castOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    ICT_DEBUG("CastLikeOpToEmitCLowering: process op: \n");
    ICT_DEBUG(*castOp.getOperation());

    assert(castOp->getNumResults() == 1);
    
    auto type = getTypeConverter()->convertType(castOp->getResult(0).getType());
    auto inputType = adaptor.getOperands().front().getType();
    if (type == inputType) {
      rewriter.replaceOp(castOp, adaptor.getOperands().front());
      return success();
    }

    if (isa<IndexType>(type) || isa<IndexType>(inputType))
      rewriter.replaceOpWithNewOp<arith::IndexCastOp>(castOp, type, adaptor.getOperands().front());
    else {
      auto cast = rewriter.replaceOpWithNewOp<emitc::CastOp>(
          castOp, type, adaptor.getOperands().front());
      if constexpr (std::is_same_v<CastLikeOp, arith::ExtUIOp> ||
                    std::is_same_v<CastLikeOp, arith::UIToFPOp>)
        cast->setAttr("cvmcc.unsigned_source", rewriter.getUnitAttr());
    }
    return success();
  }
};

template <typename SrcOpTy, typename DstOpTy>
struct ArithBinOpToEmitCLowering : public OpConversionPattern<SrcOpTy> {
  using OpConversionPattern<SrcOpTy>::OpConversionPattern;
  using OpAdaptor = typename SrcOpTy::Adaptor;

  LogicalResult
  matchAndRewrite(SrcOpTy binOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = binOp.getType();
    if (isa<VectorType>(type))
      return failure();
    
    rewriter.replaceOpWithNewOp<DstOpTy>(binOp, type, adaptor.getOperands());
    return success();
  }
};

struct VectorExtractToNPULowering : public OpConversionPattern<vector::ExtractOp> {
  using OpConversionPattern::OpConversionPattern;
  
  LogicalResult
  matchAndRewrite(vector::ExtractOp extractOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (extractOp.hasDynamicPosition())
      return failure();
   
    auto indices = extractOp.getStaticPosition();
    if (indices.size() != 1 || indices[0] != 0)
      return failure();
    
    rewriter.replaceOpWithNewOp<npu::LoadF32Op>(
        extractOp, extractOp.getType(), adaptor.getVector());
    return success();
  }
};

struct ArithNegFOpToEmitCLowering : public OpConversionPattern<arith::NegFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::NegFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    if (auto vecType = dyn_cast<VectorType>(op.getType())) {
      auto loc = op.getLoc();
      auto zero = rewriter.create<npu::MOVEVF32Op>(
          loc, vecType, rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0f)),
          vecType.getNumElements());

      rewriter.replaceOpWithNewOp<npu::VSubF32Op>(
          op, vecType, zero, adaptor.getOperand(), vecType.getNumElements());
    } else {
      rewriter.replaceOpWithNewOp<emitc::CallOp>(
          op, op.getType(), "-", /*static_args=*/nullptr,
          /*template_args=*/nullptr, adaptor.getOperand());
    }
    return success();
  }
};

template <typename OpTy>
struct MathOpToEmitCLowering : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpAdaptor = typename OpTy::Adaptor;

  LogicalResult
  matchAndRewrite(OpTy op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    std::string callee = op->getName().stripDialect().str();
    auto type = op.getType();
    if (isa<VectorType>(type))
      return failure();

    if (callee == "absf")
      callee = "abs";
    if (callee == "ctlz")
      callee = "clz";
    
    if (type.isF32())
      callee = llvm::formatv("__cn_scalar_{0}_f32", callee);
    else if (type.isF16())
      callee = llvm::formatv("__cn_scalar_{0}_f16", callee);
    else if (type.isBF16())
      callee = llvm::formatv("__cn_scalar_{0}_bf64", callee);
    else if (auto intType = dyn_cast<IntegerType>(type))
      callee = llvm::formatv("__cn_scalar_{0}_s{1}", callee, intType.getWidth());

    rewriter.replaceOpWithNewOp<emitc::CallOp>(
        op, op->getResultTypes(), callee,
        /*static_args=*/nullptr,
        /*template_args=*/nullptr,
        adaptor.getOperands());
    return success();
  }
};

struct ArithCmpFToNPULowering : public OpConversionPattern<arith::CmpFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult 
  matchAndRewrite(arith::CmpFOp cmpOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = getTypeConverter()->convertType(cmpOp.getType());
    std::optional<emitc::CmpPredicate> predicate;

    switch (cmpOp.getPredicate()) {
    case arith::CmpFPredicate::OEQ:
    case arith::CmpFPredicate::UEQ:
      predicate = emitc::CmpPredicate::eq;
      break;
    case arith::CmpFPredicate::OGT:
    case arith::CmpFPredicate::UGT:
      predicate = emitc::CmpPredicate::gt;
      break;
    case arith::CmpFPredicate::OGE:
    case arith::CmpFPredicate::UGE:
      predicate = emitc::CmpPredicate::ge;
      break;
    case arith::CmpFPredicate::OLT:
    case arith::CmpFPredicate::ULT:
      predicate = emitc::CmpPredicate::lt;
      break;
    case arith::CmpFPredicate::OLE:
    case arith::CmpFPredicate::ULE:
      predicate = emitc::CmpPredicate::le;
      break;
    case arith::CmpFPredicate::ONE:
    case arith::CmpFPredicate::UNE:
      predicate = emitc::CmpPredicate::ne;
      break;
    default:
      break;
    }

    assert(predicate.has_value());

    if (auto vecType = dyn_cast<VectorType>(type)) {
      rewriter.replaceOpWithNewOp<npu::VCmpF32Op>(
          cmpOp, vecType, adaptor.getLhs(), adaptor.getRhs(),
          emitc::stringifyEnum(*predicate), vecType.getNumElements());
      return success();
    }

    rewriter.replaceOpWithNewOp<emitc::CmpOp>(
        cmpOp, type, *predicate, adaptor.getLhs(), adaptor.getRhs());

    return success();
  }
};

struct LLVMICmpToNPULowering : public OpConversionPattern<LLVM::ICmpOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult 
  matchAndRewrite(LLVM::ICmpOp cmpOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = getTypeConverter()->convertType(cmpOp.getType());
    std::optional<emitc::CmpPredicate> predicate;

    switch (cmpOp.getPredicate()) {
    case LLVM::ICmpPredicate::eq:
      predicate = emitc::CmpPredicate::eq;
      break;
    case LLVM::ICmpPredicate::ne:
      predicate = emitc::CmpPredicate::ne;
      break;
    case LLVM::ICmpPredicate::sgt:
    case LLVM::ICmpPredicate::ugt:
      predicate = emitc::CmpPredicate::gt;
      break;
      case LLVM::ICmpPredicate::sge:
      case LLVM::ICmpPredicate::uge:
      predicate = emitc::CmpPredicate::ge;
      break;
    case LLVM::ICmpPredicate::slt:
    case LLVM::ICmpPredicate::ult:
      predicate = emitc::CmpPredicate::lt;
      break;
    case LLVM::ICmpPredicate::sle:
    case LLVM::ICmpPredicate::ule:
      predicate = emitc::CmpPredicate::le;
      break;
      break;
    default:
      break;
    }

    assert(predicate.has_value());

    if (auto vecType = dyn_cast<VectorType>(type)) {
      rewriter.replaceOpWithNewOp<npu::VCmpF32Op>(
          cmpOp, vecType, adaptor.getLhs(), adaptor.getRhs(),
          emitc::stringifyEnum(*predicate), vecType.getNumElements());
      return success();
    }

    rewriter.replaceOpWithNewOp<emitc::CmpOp>(
        cmpOp, type, *predicate, adaptor.getLhs(), adaptor.getRhs());

    return success();
  }
};

struct ArithSelectOpToNPULowering : public OpConversionPattern<arith::SelectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::SelectOp selOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = getTypeConverter()->convertType(selOp.getType());
    if (auto vecType = dyn_cast<VectorType>(type)) {
      rewriter.replaceOpWithNewOp<npu::VFilterF32Op>(
          selOp, adaptor.getTrueValue(), adaptor.getFalseValue(),
          adaptor.getCondition(), vecType.getNumElements());
      return success();
    }

    rewriter.replaceOpWithNewOp<arith::SelectOp>(selOp, adaptor.getOperands());
    return success();
  }
};

template <typename OpTy>
struct ArithOpToEmitCCallLowering : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;
  using OpConversionPattern<OpTy>::getTypeConverter;

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    Type type = getTypeConverter()->convertType(op.getType());
    if (!isa<VectorType>(type)) {
      auto callee = llvm::StringSwitch<std::string>(op->getName().stripDialect().str())
                      .Cases("maxnumf", "maximumf", "max_f")
                      .Cases("minnumf", "minimumf", "min_f")
                      .Case("maxsi", "max_s")
                      .Case("maxui", "max_u")
                      .Case("minsi", "min_s")
                      .Case("minui", "min_u")
                      .Default(""); // TODO
      
      if (callee == "")
        return failure();

      callee = llvm::formatv("__cn_scalar_{0}{1}", callee, type.getIntOrFloatBitWidth()).str();
      rewriter.replaceOpWithNewOp<emitc::CallOp>(
          op, type, callee,
          /*static_args=*/nullptr,
          /*template_args=*/nullptr,
         adaptor.getOperands());
      
      return success();
    }
    return failure();
  }
};

// NOTE:: This function only processes vector transfer ops(i.e. read data from
// global memory or write data to global memory). Because the typeConverter will
// convert MemRef type to llvm.ptr with addrspace 0.
void mlir::populateVectorToNPUPatterns(RewritePatternSet &patterns,
                                       MLIRContext &ctx, const LLVMTypeConverter &typeConverter) {
  patterns.add<MemRefAllocaToNPULowering,
               VectorTransferReadToNPULowering,
               VectorTransferWriteToNPULowering,
               vectorBroadcastToNPULowering,
               VectorExtractToNPULowering,
               ArithAddFToNPULowering, 
               ArithSubFToNPULowering,
               ArithMulFToNPULowering,
               ArithDivFToNPULowering,
               ArithMaxNumFToNPULowering,
               ArithMinNumFToNPULowering,
               ArithSelectOpToNPULowering,
               ArithCmpFToNPULowering,
               MathExpToNPULowering,
               MathTanhToNPULowering,
               MathRsqrtToNPULowering,
               MathSqrtToNPULowering,
               MathLogToNPULowering,
               MathAbsToNPULowering,
               MathGeluToNPULowering,
               MathSigmoidToNPULowering,
               GPUBlockIdToNPULowering,
               MemRefAtomicRMWToNPULowering // TODO
              >(typeConverter, &ctx);
}

void mlir::populateLowerToEmitCPatterns(RewritePatternSet &patterns,
                                        MLIRContext &ctx, const TypeConverter &typeConverter) {
  patterns.add<ArithNegFOpToEmitCLowering,
              CastLikeOpToEmitCLowering<arith::IndexCastOp>,
              CastLikeOpToEmitCLowering<arith::ExtSIOp>,
              CastLikeOpToEmitCLowering<arith::ExtUIOp>,
              CastLikeOpToEmitCLowering<arith::TruncIOp>,
              CastLikeOpToEmitCLowering<arith::SIToFPOp>,
              CastLikeOpToEmitCLowering<arith::UIToFPOp>,
              CastLikeOpToEmitCLowering<arith::FPToSIOp>,
              CastLikeOpToEmitCLowering<arith::FPToUIOp>,
              CastLikeOpToEmitCLowering<memref::CastOp>,
              ArithBinOpToEmitCLowering<arith::AddFOp, emitc::AddOp>,
              ArithBinOpToEmitCLowering<arith::SubFOp, emitc::SubOp>,
              ArithBinOpToEmitCLowering<arith::MulFOp, emitc::MulOp>,
              ArithBinOpToEmitCLowering<arith::DivFOp, emitc::DivOp>,
              ArithBinOpToEmitCLowering<arith::RemFOp, emitc::RemOp>,
              ArithOpToEmitCCallLowering<arith::MaximumFOp>,
              ArithOpToEmitCCallLowering<arith::MinimumFOp>,
              ArithOpToEmitCCallLowering<arith::MaxSIOp>,
              ArithOpToEmitCCallLowering<arith::MaxUIOp>,
              ArithOpToEmitCCallLowering<arith::MinSIOp>,
              ArithOpToEmitCCallLowering<arith::MinUIOp>,
              MathOpToEmitCLowering<math::AbsFOp>,
              MathOpToEmitCLowering<math::LogOp>,
              MathOpToEmitCLowering<math::SqrtOp>,
              MathOpToEmitCLowering<math::RsqrtOp>,
              MathOpToEmitCLowering<math::ExpOp>,
              MathOpToEmitCLowering<math::TanhOp>,
              MathOpToEmitCLowering<math::CountLeadingZerosOp>,
              LLVMICmpToNPULowering // TODO
            >(typeConverter, &ctx);
}
