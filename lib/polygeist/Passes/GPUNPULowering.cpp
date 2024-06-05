//===- GPUNPULowering.cpp - Convert GPU and others to LLVM Dialect --------===//
//
// This file implements the conversion of the GPU and other dialects ops
// lowering to LLVM dialect ops.
//
//===----------------------------------------------------------------------===//

#include "polygeist/Passes/GPUNPULowering.h"
#include "NPU/NPUDialect.h"
#include "polygeist/Dialect.h"
#include "polygeist/Ops.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Pass/Pass.h"

#include "mlir/Analysis/DataLayoutAnalysis.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/GPUCommon/GPUCommonPass.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/OpenMPToLLVM/ConvertOpenMPToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/Passes.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Target/LLVMIR/Import.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "polygeist/Passes/Passes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/PatternMatch.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"

#include "NPU/MyDebug.h"

using namespace mlir;

/// Returns the LLVM dialect type suitable for constructing the LLVM function
/// type that has the same results as the given type. 
/// NOTE: Here we assume that only at most one result is returned.
Type convertAndPackFunctionResultType(FunctionType funcType, const TypeConverter &typeConverter) {
  SmallVector<Type> convertedResultTypes;
  if(failed(typeConverter.convertTypes(funcType.getResults(), convertedResultTypes))) {
    return nullptr;
  }
  if(convertedResultTypes.empty()) {
    return LLVM::LLVMVoidType::get(funcType.getContext());
  }
  if(convertedResultTypes.size() == 1) {
    return convertedResultTypes[0];
  }
  ICT_ERROR("functions with multiple results are not supported!");
  exit(-1);
}

// Attempt to convert the function type representing the signature of the given
// function to the LLVM dialect equivalent type. On success, return the
// converted type and the signatrue conversion object that can be used to update
// the arguments of the function's entry block.
// QUESTION: Where to update the arguments of the function's entry block?
std::optional<std::pair<LLVM::LLVMFunctionType, TypeConverter::SignatureConversion>>
convertFunctionType(gpu::GPUFuncOp gpuFuncOp, const TypeConverter &typeConverter) {
  TypeConverter::SignatureConversion signatureConversion(
      gpuFuncOp.getNumArguments());
  for(const auto &[index, type] : llvm::enumerate(gpuFuncOp.getArgumentTypes())) {
    // TODO: Need to add converFunction.
    Type convertedType = typeConverter.convertType(type);
    if(!convertedType) {
      return std::nullopt;
    }
    signatureConversion.addInputs(index, convertedType);
  }

  Type resultType = convertAndPackFunctionResultType(gpuFuncOp.getFunctionType(), typeConverter);
  if(!resultType) {
    return std::nullopt;
  }

  LLVM::LLVMFunctionType convertedFuncType = LLVM::LLVMFunctionType::get(
      resultType, signatureConversion.getConvertedTypes(),
      /*isVarArg=*/false);
  return std::make_pair(convertedFuncType, signatureConversion);
}


struct myGPUFuncOpLowering : public ConvertOpToLLVMPattern<gpu::GPUFuncOp> {
private: 
  // The address space to use for `alloca`s in private memory.
  unsigned allocaAddrSpace;

  // The attribute name to use instead of `gpu.kernel`.
  StringAttr kernelAttributeName;

public:
  using ConvertOpToLLVMPattern<gpu::GPUFuncOp>::ConvertOpToLLVMPattern;
  myGPUFuncOpLowering(LLVMTypeConverter &converter, unsigned allocaAddrSpace,
                    StringAttr kernelAttributeName)
      : ConvertOpToLLVMPattern<gpu::GPUFuncOp>(converter),
        allocaAddrSpace(allocaAddrSpace),
        kernelAttributeName(kernelAttributeName) {}
  
  LogicalResult 
  matchAndRewrite(gpu::GPUFuncOp gpuFuncOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ICT_DEBUG("lalalalalalalalalalalala \n");
    ICT_DEBUG("myGPUFuncOpLowering::matchAndRewrite() entering, the gpuFuncOp: ");
    gpuFuncOp.dump();
    ICT_DEBUG("myGPUFuncOpLowering::matchAndRewrite() entering, the gpuFuncOp: end");
    Location loc = gpuFuncOp.getLoc();
    auto typePair = convertFunctionType(gpuFuncOp, *typeConverter);
    if (!typePair) {
      ICT_ERROR("failed to convert function signature");
      exit(-1);
    }
    auto [funcType, signatureConversion] = *typePair;
    auto llvmFuncOp = rewriter.create<LLVM::LLVMFuncOp>(
        gpuFuncOp.getLoc(), gpuFuncOp.getName(), funcType,
        LLVM::Linkage::External, /*dsoLocal*/ false, /*cconv*/ LLVM::CConv::C,
        /*comdat=*/nullptr/*, attrs = {}*/);
    
    // Move the region to the new function, update the entry block signature.
    rewriter.inlineRegionBefore(gpuFuncOp.getBody(), llvmFuncOp.getBody(),
                                llvmFuncOp.end());

    if (failed(rewriter.convertRegionTypes(
            &llvmFuncOp.getBody(), *typeConverter, &signatureConversion)))
      ICT_ERROR("failed to apply signature conversion");

    ICT_DEBUG("myGPUFuncOpLowering::matchAndRewrite(), the llvmFuncOp: ");
    llvmFuncOp.dump();
    ICT_DEBUG("myGPUFuncOpLowering::matchAndRewrite(), the llvmFuncOp: end");
    rewriter.eraseOp(gpuFuncOp);
    return success();
  }
};

Type myMYMYMYConvertMemrefElementTypeForLLVMPointer(
    MemRefType type, const LLVMTypeConverter &converter) {
  Type converted = converter.convertType(type.getElementType());
  if (!converted)
    return Type();

  if (type.getRank() == 0) {
    return converted;
  }

  // Only the leading dimension can be dynamic.
  if (llvm::any_of(type.getShape().drop_front(), ShapedType::isDynamic))
    return Type();

  // Only identity layout is supported.
  // TODO: detect the strided layout that is equivalent to identity
  // given the static part of the shape.
  if (!type.getLayout().isIdentity())
    return Type();

  if (type.getRank() > 0) {
    for (int64_t size : llvm::reverse(type.getShape().drop_front()))
      converted = LLVM::LLVMArrayType::get(converted, size);
  }
  return converted;
}


struct MySubIndexOpLowering : public ConvertOpToLLVMPattern<mlir::polygeist::SubIndexOp> {
  using ConvertOpToLLVMPattern<mlir::polygeist::SubIndexOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(mlir::polygeist::SubIndexOp subViewOp, OpAdaptor transformed,
                  ConversionPatternRewriter &rewriter) const override {
    ICT_DEBUG("GPUNPULowering.cpp::MySubIndexOpLowering::matchAndRewrite(): enter.\n");
    auto loc = subViewOp.getLoc();

    if (!subViewOp.getSource().getType().isa<MemRefType>()) {
      llvm::errs() << " func: " << subViewOp->getParentOfType<func::FuncOp>()
                   << "\n";
      llvm::errs() << " sub: " << subViewOp << " - " << subViewOp.getSource()
                   << "\n";
    }
    auto sourceMemRefType = subViewOp.getSource().getType().cast<MemRefType>();

    auto viewMemRefType = subViewOp.getType().cast<MemRefType>();

    if (transformed.getSource().getType().isa<LLVM::LLVMPointerType>()) {
      SmallVector<Value, 2> indices = {transformed.getIndex()};
      auto t = transformed.getSource().getType().cast<LLVM::LLVMPointerType>();
      auto elTy = myMYMYMYConvertMemrefElementTypeForLLVMPointer(
          subViewOp.getSource().getType(), *getTypeConverter());
      if (viewMemRefType.getShape().size() !=
          sourceMemRefType.getShape().size()) {
        auto zero = rewriter.create<arith::ConstantIntOp>(loc, 0, 64);
        indices.push_back(zero);
      }
      assert(t.isOpaque());
      if (!elTy.isa<LLVM::LLVMArrayType, LLVM::LLVMStructType>())
        assert(indices.size() == 1);
      auto ptr = rewriter.create<LLVM::GEPOp>(loc, t, elTy,
                                              transformed.getSource(), indices);
      std::vector ptrs = {ptr.getResult()};
      rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(
          subViewOp, LLVM::LLVMPointerType::get(subViewOp.getContext(), 6),
          ptrs);
      llvm::errs() << "GPUNPULowering.cpp::MySubIndexOpLowering::matchAndRewrite(): run OK.\n";
      return success();
    }

    MemRefDescriptor targetMemRef(transformed.getSource());
    Value prev = targetMemRef.alignedPtr(rewriter, loc);
    Value idxs[] = {transformed.getIndex()};

    llvm::errs() << "GPUNPULowering.cpp::MySubIndexOpLowering::matchAndRewrite(): not 1. run OK.\n";

    SmallVector<Value, 4> sizes;
    SmallVector<Value, 4> strides;

    if (sourceMemRefType.getShape().size() !=
        viewMemRefType.getShape().size()) {
      if (sourceMemRefType.getShape().size() !=
          viewMemRefType.getShape().size() + 1) {
        return failure();
      }
      size_t sz = 1;
      for (size_t i = 1; i < sourceMemRefType.getShape().size(); i++) {
        if (sourceMemRefType.getShape()[i] == ShapedType::kDynamic)
          return failure();
        sz *= sourceMemRefType.getShape()[i];
      }
      Value cop = rewriter.create<LLVM::ConstantOp>(
          loc, idxs[0].getType(),
          rewriter.getIntegerAttr(idxs[0].getType(), sz));
      idxs[0] = rewriter.create<LLVM::MulOp>(loc, idxs[0], cop);
      for (size_t i = 1; i < sourceMemRefType.getShape().size(); i++) {
        sizes.push_back(targetMemRef.size(rewriter, loc, i));
        strides.push_back(targetMemRef.stride(rewriter, loc, i));
      }
    } else {
      for (size_t i = 0; i < sourceMemRefType.getShape().size(); i++) {
        sizes.push_back(targetMemRef.size(rewriter, loc, i));
        strides.push_back(targetMemRef.stride(rewriter, loc, i));
      }
    }

    // nexRef.setOffset(targetMemRef.offset());
    // nexRef.setSize(targetMemRef.size());
    // nexRef.setStride(targetMemRef.stride());

    if (false) {
      Value baseOffset = targetMemRef.offset(rewriter, loc);
      Value stride = targetMemRef.stride(rewriter, loc, 0);
      Value offset = transformed.getIndex();
      Value mul = rewriter.create<LLVM::MulOp>(loc, offset, stride);
      baseOffset = rewriter.create<LLVM::AddOp>(loc, baseOffset, mul);
      targetMemRef.setOffset(rewriter, loc, baseOffset);
    }

    MemRefDescriptor nexRef = createMemRefDescriptor(
        loc, subViewOp.getType(), targetMemRef.allocatedPtr(rewriter, loc),
        rewriter.create<LLVM::GEPOp>(loc, prev.getType(), prev, idxs), sizes,
        strides, rewriter);

    rewriter.replaceOp(subViewOp, {nexRef});
    llvm::errs() << "GPUNPULowering.cpp::MySubIndexOpLowering::matchAndRewrite(): not 2. run OK.\n";
    return success();
  }
};

struct MyMemref2PointerOpLowering
    : public ConvertOpToLLVMPattern<mlir::polygeist::Memref2PointerOp> {
  using ConvertOpToLLVMPattern<mlir::polygeist::Memref2PointerOp>::ConvertOpToLLVMPattern;

  MyMemref2PointerOpLowering(LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<mlir::polygeist::Memref2PointerOp>(converter) {}

  LogicalResult
  matchAndRewrite(mlir::polygeist::Memref2PointerOp op, OpAdaptor transformed,
                  ConversionPatternRewriter &rewriter) const override {
    ICT_DEBUG("GPUNPULowering.cpp::MyMemref2PointerOpLowering::matchAndRewrite(): enter.\n");
    auto loc = op.getLoc();

    auto LPT = op.getType().cast<LLVM::LLVMPointerType>();
    auto space0 = op.getSource().getType().dyn_cast<MemRefType>().getMemorySpaceAsInt();
    if (transformed.getSource().getType().isa<LLVM::LLVMPointerType>()) {
      mlir::Value ptr = rewriter.create<LLVM::BitcastOp>(
          loc, LLVM::LLVMPointerType::get(op.getContext(), 6),
          transformed.getSource());
      if (6 != LPT.getAddressSpace())
        ptr = rewriter.create<LLVM::AddrSpaceCastOp>(loc, LPT, ptr);
      rewriter.replaceOp(op, {ptr});
      llvm::errs() << "GPUNPULowering.cpp::MyMemref2PointerOpLowering::matchAndRewrite(): run OK.\n";
      return success();
    }

    // MemRefDescriptor sourceMemRef(operands.front());
    MemRefDescriptor targetMemRef(
        transformed.getSource()); // MemRefDescriptor::undef(rewriter, loc,
                                  // targetDescTy);

    // Offset.
    Value baseOffset = targetMemRef.offset(rewriter, loc);
    Value ptr = targetMemRef.alignedPtr(rewriter, loc);
    Value idxs[] = {baseOffset};
    ptr = rewriter.create<LLVM::GEPOp>(loc, ptr.getType(), ptr, idxs);
    ptr = rewriter.create<LLVM::BitcastOp>(
        loc, LLVM::LLVMPointerType::get(op.getContext(), space0), ptr);
    if (space0 != LPT.getAddressSpace())
      ptr = rewriter.create<LLVM::AddrSpaceCastOp>(loc, LPT, ptr);
  
    llvm::errs() << "GPUNPULowering.cpp::MyMemref2PointerOpLowering::matchAndRewrite(): not run OK.\n";

    rewriter.replaceOp(op, {ptr});
    return success();
  }
};


void mlir::populateGPUFuncToLLVMPatterns(RewritePatternSet &patterns,
                                         LLVMTypeConverter &typeConverter,
                                         std::string gpuTarget) {
  patterns.add<myGPUFuncOpLowering>(
      typeConverter,
      /*allocaAddrSpace=*/0,
      StringAttr::get(&typeConverter.getContext(),
                      NVVM::NVVMDialect::getKernelFuncAttrName()));
}

void mlir::populatePartPolygeistToLLVMPatterns(RewritePatternSet &patterns,
                                         LLVMTypeConverter &typeConverter) {
  patterns.add<MySubIndexOpLowering, MyMemref2PointerOpLowering>(typeConverter);
}
