//===- NPUTransforms.cpp - Transforms inside NPU Dialect --------===//
//
// This file implements the transforms from NPU dialect to NPU dialect,
// simplify some ops, to enable the lowering to backend.
//
// 这个文件/pass可以作为NPU dialect上下两层的分界点. 上层NPU语义更通用,
// 部分引入了device Intrinsic的概念和语义, 下层NPU是根据平台不同, 硬件特性不同,
// 进行不同的simplify而得到的. 比如昇腾上不支持i32的div, 那就在这里把它进行拆解,
// 拆解成标量的计算. 拆解前是上层NPU, 拆解后就是下层NPU了, 平台不同,
// 下层NPU也会不同.
//
//===----------------------------------------------------------------------===//

#include "NPU/Passes/PassDetails.h"
#include "NPU/Passes/SimplifyNPU.h"
#include "NPU/NPUDialect.h"
#include "NPU/Passes/Passes.h"
#include "polygeist/Dialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/Casting.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Transforms/DialectConversion.h"
#include "NPU/MyDebug.h"
#include <queue>

using namespace mlir;
using namespace npu;

// npu.constant_i32_scalar_vector -> npu.broad_cast_i32
struct NPUConstantI32ScalarVectorOpTransform : public OpRewritePattern<npu::ConstantI32ScalarVectorOp> {
  using OpRewritePattern<npu::ConstantI32ScalarVectorOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(npu::ConstantI32ScalarVectorOp op,
                                PatternRewriter &rewriter) const final {
    ICT_DEBUG("NPUConstantI32ScalarVectorOpTransform: process op: \n");
    op.dump();
    auto resVectorValue = op.getRes();
    auto resVectorType = resVectorValue.getType();
    auto resVectorTypePtr = llvm::dyn_cast_if_present<VectorType>(resVectorType);
    if (!resVectorTypePtr) return success();
    if(resVectorTypePtr.getShape().size() != 1) {
      ICT_ERROR("NPUConstantI32ScalarVectorOpTransform: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = resVectorTypePtr.getShape()[0];
    int32_t constantInt = op.getValue();
    // get Value from constantValue.
    auto constantValue = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getIntegerType(32), rewriter.getI32IntegerAttr(constantInt));
    rewriter.replaceOpWithNewOp<npu::BroadCastI32Op>(op, resVectorTypePtr,
                                                     constantValue, numElements);
    return success();
  }
};

// npu.constant_f32_scalar_vector -> npu.movev_f32
struct NPUConstantF32ScalarVectorOpTransform : public OpRewritePattern<npu::ConstantF32ScalarVectorOp> {
  using OpRewritePattern<npu::ConstantF32ScalarVectorOp>::OpRewritePattern;
  
  LogicalResult matchAndRewrite(npu::ConstantF32ScalarVectorOp op,
                                PatternRewriter &rewriter) const final {
    ICT_DEBUG("NPUConstantF32ScalarVectorOpTransform: process op: \n");
    op.dump();
    auto resVectorValue = op.getRes();
    auto resVectorType = resVectorValue.getType();
    auto resVectorTypePtr = llvm::dyn_cast_if_present<VectorType>(resVectorType);
    if (!resVectorTypePtr) return success();
    if(resVectorTypePtr.getShape().size() != 1) {
      ICT_ERROR("NPUConstantF32ScalarVectorOpTransform: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = resVectorTypePtr.getShape()[0];
    float constantFloat = op.getValue().convertToFloat();
    // get Value from constantValue.
    auto constantValue = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getF32Type(), rewriter.getF32FloatAttr(constantFloat));
    rewriter.replaceOpWithNewOp<npu::MOVEVF32Op>(op, resVectorTypePtr,
                                                 constantValue, numElements);
    return success();
  }
};

// %4 = "npu.constant_i32_vector"() <{values = dense<[0, 1, 2, 3, 4, 5, 6, 7]> :
// vector<8xi32>}> : () -> vector<8xi32> npu.constant_i32_vector
// ->
// %4 = npu.broad_cast_i32 0, 8
// scf.for %i = %c0 to %c8 step %c1 {
//   npu.assign_ub_i32 %4[%i] = %i
// }
//
// 生成一个scf.for好一些, 还是直接展开生成8个npu.assign_ub_i32好一些?
// 看起来在我们的场景中, 似乎都是可以展开的, 因为向量化因子是确定的.
// 选择了直接生成展开的8个npu.assign_ub_i32.
struct NPUConstantI32VectorOpTransform : public OpRewritePattern<npu::ConstantI32VectorOp> {
  using OpRewritePattern<npu::ConstantI32VectorOp>::OpRewritePattern;
  
  LogicalResult matchAndRewrite(npu::ConstantI32VectorOp op, 
                                PatternRewriter &rewriter) const final {
    ICT_DEBUG("NPUConstantI32VectorOpTransform: process op: \n");
    op.dump();
    auto resVectorValue = op.getRes();
    auto resVectorType = resVectorValue.getType();
    auto resVectorTypePtr = llvm::dyn_cast_if_present<VectorType>(resVectorType);
    if (!resVectorTypePtr) return success();
    if(resVectorTypePtr.getShape().size() != 1) {
      ICT_ERROR("NPUConstantI32VectorOpTransform: vector shape size is not 1\n");
      exit(-1);
    }
    auto numElements = resVectorTypePtr.getShape()[0];

    // get constant int array.
    auto valeAttr = op.getValues();
    auto denseAttr = valeAttr.dyn_cast<DenseIntElementsAttr>();
    if (!denseAttr) {
      ICT_ERROR("NPUConstantI32VectorOpTransform: values is not DenseIntElementsAttr\n");
      exit(-1);
    }
    auto constantValues = denseAttr.getValues<int32_t>();
    if (constantValues.size() != numElements) {
      ICT_ERROR("NPUConstantI32VectorOpTransform: values size is not equal to numElements\n");
      exit(-1);
    }
    // collect all constant values into a vector.
    llvm::SmallVector<int32_t, 8> constantValuesArray;
    for (auto value : constantValues) {
      constantValuesArray.push_back(value);
    }

    // declare an array.
    // TODO: 这里的数组声明, 理论上直接用npu.alloca之类的指令声明一个vector就OK, 应该不用这么麻烦的；
    // NPU中, vector的产生模式需要考虑一下, 包括result是作为op的返回值, 还是包含在arguments中. 
    // 在现在暂时的设计中, 这里用什么值去初始化这个vector都是可以的, 只不过这里选了0.
    auto zeroValue = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getIntegerType(32), rewriter.getI32IntegerAttr(0));
    auto broadCastI32Op = rewriter.create<npu::BroadCastI32Op>(
        op.getLoc(), resVectorTypePtr, zeroValue, numElements);
    // auto broadCastI32Op = rewriter.replaceOpWithNewOp<npu::BroadCastI32Op>(
    //     op, resVectorTypePtr, zeroValue, numElements);
    auto vectorValue = broadCastI32Op.getRes();

    for(unsigned i = 0; i < numElements; i++) {
      rewriter.create<npu::AssignUBI32Op>(op.getLoc(), vectorValue, i, constantValuesArray[i]);
    }
    rewriter.replaceOp(op, broadCastI32Op);
    return success();
  }
};

// npu.mov_ub_to_out_masked
// ->
// mov_out_to_ub + sel + mov_ub_to_out
struct NPUMovUBToOutMaskedOpTransform : public OpRewritePattern<npu::MovUBToOutMaskedOp> {
  using OpRewritePattern<npu::MovUBToOutMaskedOp>::OpRewritePattern;
  
  LogicalResult matchAndRewrite(npu::MovUBToOutMaskedOp op, 
                                PatternRewriter &rewriter) const final {
    ICT_DEBUG("NPUMovUBToOutMaskedOpTransform: process op: \n");
    op.dump();

    auto dsrAddr = op.getDstAddr();
    auto valueToStore = op.getValueToStore();
    auto valueToStoreType = valueToStore.getType();
    auto mask = op.getMask();
    uint32_t numElements = op.getNumElems();

    // generate mov_out_to_ub
    auto movOutToUBOp = rewriter.create<npu::MovOutToUBOp>(
        op.getLoc(), valueToStoreType, dsrAddr, numElements);
    
    // generate sel
    auto selOp = rewriter.create<npu::VSelOp>(op.getLoc(), valueToStoreType,
                                             mask, movOutToUBOp.getRes(),
                                             valueToStore, numElements);
    
    // generate mov_ub_to_out
    auto movUBToOutOp = rewriter.create<npu::MovUBToOutOp>(
        op.getLoc(), dsrAddr, selOp.getRes(), numElements);
    
    rewriter.replaceOp(op, movUBToOutOp);
    return success();
  }
};

// 因为昇腾不支持i32的div, 所以这里需要把它拆解成标量的计算. 依然选择进行展开.
// %28 = "npu.vdiv_i32"(%27, %17) <{numElems = 8 : i32}> : (vector<8xi32>, vector<8xi32>) -> vector<8xi32>
// ->
// for(int i_div = 0; i_div < 8; i_div++) {
//   int32_t i_5_arg3_vec_ele = *((__ubuf__ int32_t *)i_5_arg3_vec + i_div);
//   int32_t i_6_32_vec_ele = *((__ubuf__ int32_t *)i_6_32_vec + i_div);
//   *((__ubuf__ int32_t *)i_7 + i_div) = i_5_arg3_vec_ele / i_6_32_vec_ele;
// }
//
// npu.load + npu.load + arith.divsi + npu.store
// %lhs0 = npu.load_ub_i32(%27, 0); %rhs0 = npu.load_ub_i32(%17, 0); %res0 = arith.divsi %lhs0, %rhs0; npu.store_ub_i32 %28, %res0, 0
// %lhs1 = npu.load_ub_i32(%27, 1); %rhs1 = npu.load_ub_i32(%17, 1); %res1 = arith.divsi %lhs1, %rhs1; npu.store_ub_i32 %28, %res1, 1
// ...
// %lhs7 = npu.load_ub_i32(%27, 7); %rhs7 = npu.load_ub_i32(%17, 7); %res7 = arith.divsi %lhs7, %rhs7; npu.store_ub_i32 %28, %res7, 7
struct NPUVDivI32OpTransformScalarLoop : public OpRewritePattern<npu::VDivI32Op> {
  using OpRewritePattern<npu::VDivI32Op>::OpRewritePattern;
  
  LogicalResult matchAndRewrite(npu::VDivI32Op op, 
                                PatternRewriter &rewriter) const final {
    ICT_DEBUG("NPUVDivI32OpTransformScalarLoop: process op: \n");
    op.dump();

    auto lhs = op.getLhs();
    auto rhs = op.getRhs();
    auto res = op.getRes();
    uint32_t numElements = op.getNumElems();
    auto resType = res.getType();
    auto resVecType = llvm::dyn_cast_if_present<VectorType>(resType);
    if (!resVecType) return success();
    if(resVecType.getShape().size() != 1) {
      ICT_ERROR("NPUVDivI32OpTransformScalarLoop: vector shape size is not 1\n");
      exit(-1);
    }
    // get element type:
    auto elemType = resVecType.getElementType();

    // generate npu.alloca: vector<Nxi32>
    auto newResOp = rewriter.create<npu::AllocaUBVectorOp>(op.getLoc(), resVecType, numElements);
    auto newRes = newResOp.getRes();

    for(unsigned i = 0; i < numElements; i++) {
      auto lhsEle = rewriter.create<npu::LoadUBI32Op>(op.getLoc(), elemType, lhs, i);
      auto rhsEle = rewriter.create<npu::LoadUBI32Op>(op.getLoc(), elemType, rhs, i);
      auto resEle = rewriter.create<arith::DivSIOp>(op.getLoc(), lhsEle, rhsEle);
      rewriter.create<npu::StoreUBI32Op>(op.getLoc(), newRes, i, resEle.getResult());
    }
    rewriter.replaceOp(op, newResOp);
    return success();
  }
};


// 针对昇腾上的int32_t类型vector div，另一种实现方式：
// 先将int32_t类型的vector转换成float类型的vector，然后进行float类型的vector div，再把结果转换回int32_t类型的vector。
// %28 = "npu.vdiv_i32"(%27, %17) <{numElems = 8 : i32}> : (vector<8xi32>, vector<8xi32>) -> vector<8xi32>
// ->
// %29 = npu.vi32_to_vf32 %27
// %30 = npu.vi32_to_vf32 %17
// %31 = npu.vdiv_f32 %29, %30
// %32 = npu.vf32_to_vi32 %31
struct NPUVDivI32OpTransform : public OpRewritePattern<npu::VDivI32Op> {
  using OpRewritePattern<npu::VDivI32Op>::OpRewritePattern;
  
  LogicalResult matchAndRewrite(npu::VDivI32Op op, 
                                PatternRewriter &rewriter) const final {
    ICT_DEBUG("NPUVDivI32OpTransform: process op: \n");
    op.dump();

    auto lhs = op.getLhs();
    auto rhs = op.getRhs();
    auto res = op.getRes();
    uint32_t numElements = op.getNumElems();
    auto resType = res.getType();
    auto resVecType = llvm::dyn_cast_if_present<VectorType>(resType);
    if (!resVecType) return success();
    if(resVecType.getShape().size() != 1) {
      ICT_ERROR("NPUVDivI32OpTransform: vector shape size is not 1\n");
      exit(-1);
    }
    // get float vector type:
    auto floatVecType = VectorType::get(resVecType.getShape(), rewriter.getF32Type());

    // generate npu.vi32_to_vf32
    auto lhsF32Op = rewriter.create<npu::VI32ToVF32Op>(op.getLoc(), floatVecType, lhs);
    auto rhsF32Op = rewriter.create<npu::VI32ToVF32Op>(op.getLoc(), floatVecType, rhs);

    // generate npu.vdiv_f32
    auto resF32Op = rewriter.create<npu::VDivF32Op>(op.getLoc(), floatVecType, lhsF32Op.getRes(), rhsF32Op.getRes(), numElements);

    // generate npu.vf32_to_vi32
    auto resI32Op = rewriter.create<npu::VF32ToVI32Op>(op.getLoc(), resVecType, resF32Op.getRes());

    rewriter.replaceOp(op, resI32Op);
    return success();
  }
};














// TODO: 这个函数需要typeConverter吗? 既然都是在NPU dialect内部的转换,
// 似乎理论上不需要typeConverter?
void mlir::populateNPUTransformsPatterns(RewritePatternSet &patterns,
                                         MLIRContext &ctx) {
  patterns.add<NPUConstantI32ScalarVectorOpTransform,
               NPUConstantF32ScalarVectorOpTransform,
               NPUVDivI32OpTransform,
               NPUMovUBToOutMaskedOpTransform, 
               NPUConstantI32VectorOpTransform>(
      &ctx);
}

namespace SimplifyNPUSpace{
struct SimplifyNPUPass : public SimplifyNPUBase<SimplifyNPUPass> {

  void runOnOperation() override;
};
} // namespace SimplifyNPUSpace

using namespace SimplifyNPUSpace;

void SimplifyNPUPass::runOnOperation() {
  ICT_DEBUG("SimplifyNPUPass::runOnOperation(): before execute:\n");
  getOperation()->dump();
  ICT_DEBUG("SimplifyNPUPass::runOnOperation(): before execute: end\n");

  {
    getOperation()->walk([&](gpu::GPUFuncOp gpuFunc) {
      // Simplify NPU dialect ops: split some ops to a simpler form.
      RewritePatternSet patterns(&getContext());
      populateNPUTransformsPatterns(patterns, getContext());
      
      // Note: 这里不能用applyPartialConversion(), 会不起作用；
      GreedyRewriteConfig config;
      (void)applyPatternsAndFoldGreedily(gpuFunc, std::move(patterns), config);
    });
  }

  ICT_DEBUG("SimplifyNPUPass::runOnOperation(): after execute:\n");
  getOperation()->dump();
  ICT_DEBUG("SimplifyNPUPass::runOnOperation(): after execute: end\n");
}





std::unique_ptr<Pass> mlir::npu::createSimplifyNPUPass() {
  return std::make_unique<SimplifyNPUPass>();
}