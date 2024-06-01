//===- GPUNPULowering.cpp - Convert GPU and others to LLVM Dialect --------===//
//
// This file implements the conversion of the GPU and other dialects ops
// lowering to LLVM dialect ops.
//
//===----------------------------------------------------------------------===//

#include "polygeist/Passes/GPUNPULowering.h"
#include "NPU/NPUDialect.h"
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

// src operation: a = call @nvvm.fmax.f32(b, c)
// ->
// dst operation: 
//    i = fcmp ogt float b, c
//    a = select i, b, c
struct myNVLibCallOpLowering : public ConvertOpToLLVMPattern<func::CallOp> {
  using ConvertOpToLLVMPattern<func::CallOp>::ConvertOpToLLVMPattern;

  LogicalResult 
  matchAndRewrite(func::CallOp callOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // In now cases, there should be only call to __nv_fmaxf, __nv_rsqrtf in the function.
    if(callOp.getCallee() == "__nv_fmaxf") {
      
      ICT_DEBUG(
          "myNVLibCallOpLowering::matchAndRewrite() match the __nv_fmaxfOp");
      Location loc = callOp.getLoc();

      auto operands = adaptor.getOperands();
      Value b = operands[0];
      Value c = operands[1];
      
      Value i = rewriter.create<LLVM::FCmpOp>(loc, LLVM::FCmpPredicate::ogt, b, c);
      Value result = rewriter.create<LLVM::SelectOp>(loc, i, b, c);
      rewriter.replaceOp(callOp, result);
      return success();
    } else if(callOp.getCallee() == "__nv_rsqrtf") {
      ICT_DEBUG(
          "myNVLibCallOpLowering::matchAndRewrite() match the __nv_rsqrtfOp");
      // Ascend scalar support sqrt operation, so we can lowering the
      // __nv_rsqrtf to the following llvm intrinsics and instrucitons:
      // a = __nv_rsqrtf(b)
      //  ->
      //    c = llvm.intr.sqrt(b)
      //    a = fdiv(1.0, c)
      //
      Location loc = callOp.getLoc();
      auto operands = adaptor.getOperands();
      Value b = operands[0];
      Value c = rewriter.create<LLVM::SqrtOp>(loc, b);
      Value one = rewriter.create<LLVM::ConstantOp>(
          loc, rewriter.getF32Type(), rewriter.getF32FloatAttr(1.0));
      Value result = rewriter.create<LLVM::FDivOp>(loc, one, c);
      rewriter.replaceOp(callOp, result);
      return success();
    } else {
      ICT_ERROR("myNVLibCallOpLowering::matchAndRewrite() match the unknown "
                "operation: __nv_fmaxf, __nv_rsqrtf, the callee is: ");
      ICT_DEBUG(callOp.getCallee());
      exit(-1);
    }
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

void mlir::populateNVLibCallToLLVMConversionPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns) {
  patterns.add<myNVLibCallOpLowering>(typeConverter);
}