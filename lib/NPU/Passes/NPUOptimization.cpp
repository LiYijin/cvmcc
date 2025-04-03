//===- NPUOptimization.cpp - NPU Level Optimizations --------===//
//
// This file implements some special optimizations on NPU Dialect.
//
//===----------------------------------------------------------------------===//

#include "NPU/NPUDialect.h"
#include "NPU/Passes/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/TypeSwitch.h"

#include <memory>
#include <optional>

using namespace mlir;
using namespace npu;

namespace {

using ReductionKind = arith::AtomicRMWKind;

struct ReductionInfo {
  Operation *op;
  int64_t iterNumber;
};

static FailureOr<ReductionInfo> matchSerialReductionLoop(scf::ForOp forOp) {
  ReductionInfo reduceInfo;
  if (forOp->getNumResults() != 1 ||
      !isa<VectorType>(forOp.getResult(0).getType()))
    return failure();

  auto cstStep = forOp.getConstantStep();
  if (!cstStep || !cstStep.value().isOne())
    return failure();

  auto lb = forOp.getLowerBound();
  auto ub = forOp.getUpperBound();

  APInt lowerBound, upperBound;
  if (matchPattern(lb, m_ConstantInt(&lowerBound)) &&
      matchPattern(ub, m_ConstantInt(&upperBound))) {
    reduceInfo.iterNumber = upperBound.getSExtValue() - lowerBound.getSExtValue();
  } else if (auto addIOp = ub.getDefiningOp<arith::AddIOp>()) {
    APInt offset;
    if (addIOp.getLhs() == lb && matchPattern(addIOp.getRhs(), m_ConstantInt(&offset))) {
      reduceInfo.iterNumber = offset.getSExtValue();
    } else {
      return failure();
    }
  } else {
    return failure();
  }

  auto yieldOp = dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  auto iterVal = forOp.getRegionIterArgs().front();
  
  reduceInfo.op = yieldOp.getResults().front().getDefiningOp();
  assert(reduceInfo.op != nullptr);

  if (isa<npu::VAddF32Op, npu::VMulF32Op>(reduceInfo.op) &&
      (reduceInfo.op->getOperand(0) == iterVal ||
       reduceInfo.op->getOperand(1) == iterVal))
    return reduceInfo;
  
  return failure();
}

FailureOr<std::pair<Value, Value>>
getAddrBaseAndOffset(Value ptr) {
  auto GEP = ptr.getDefiningOp<LLVM::GEPOp>();
  if (!GEP || GEP.getIndices().size() != 1 ||
       GEP.getDynamicIndices().size() != 1)
    return failure();

  Value offset = GEP.getDynamicIndices().front();
  while (!isa<IndexType>(offset.getType())) {
    auto defOp = offset.getDefiningOp();
    if (isa<UnrealizedConversionCastOp>(defOp) ||
        isa<arith::IndexCastOp>(defOp) ||
        isa<emitc::CastOp>(defOp)) {
      offset = defOp->getOperand(0);
      continue;
    }
    return failure();
  }

  return std::make_pair(GEP.getBase(), offset);
}

FailureOr<std::pair<Value, Value>>
getAddrBaseAndOffset(memref::LoadOp loadOp) {
  auto indices = loadOp.getIndices();
  if (indices.size() != 1)
    return failure();
  return std::make_pair(loadOp.getMemRef(), indices.front());
}

struct NPUMlpPattern : public RewritePattern {
  NPUMlpPattern(MLIRContext *context)
    : RewritePattern("scf.for", 1, context) {}
  
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const final {
    auto forOp = dyn_cast<scf::ForOp>(op);
    auto reduceInfo = matchSerialReductionLoop(forOp);
    if (failed(reduceInfo))
      return failure();
    
    auto vaddOp = cast<npu::VAddF32Op>((*reduceInfo).op);
    if (!vaddOp)
      return failure();

    auto vmulsOp = vaddOp.getLhs().getDefiningOp<npu::VMulSF32Op>();
    if (!vmulsOp)
      return failure();
    
    auto lhs = vmulsOp.getLhs();
    auto rhs = vmulsOp.getRhs();

    assert(isa<VectorType>(lhs.getType()) &&
           isa<FloatType>(rhs.getType()));
    
    auto cols = vmulsOp.getNumElems();
    auto rows = (*reduceInfo).iterNumber;

    auto loadVOp = lhs.getDefiningOp<npu::MovOutToUBOp>();
    auto loadSOp = rhs.getDefiningOp<memref::LoadOp>();
    
    if (!loadVOp || !loadSOp)
      return failure();

    auto pairV = getAddrBaseAndOffset(loadVOp.getSrcAddr());
    auto pairS = getAddrBaseAndOffset(loadSOp);

    if (failed(pairV) || failed(pairS))
      return failure();

    auto [baseV, offsetV] = *pairV;
    auto [baseS, offsetS] = *pairS;

    auto inductor = forOp.getInductionVar();
    if (!isa<LLVM::LLVMPointerType>(baseS.getType()))
      baseS = rewriter.create<UnrealizedConversionCastOp>(forOp.getLoc(),
                LLVM::LLVMPointerType::get(rewriter.getContext()), baseS).getResult(0);

    if (offsetS != inductor)
      return failure();

    auto defOp = offsetV.getDefiningOp();
    if (!defOp || !isa<arith::MulIOp, arith::MulSIExtendedOp, arith::MulUIExtendedOp>(defOp))
      return failure();

    auto a = defOp->getOperand(0);
    auto b = defOp->getOperand(1);

    if (a != inductor)
      std::swap(a, b);
    
    APInt stride;
    if (a != inductor || !matchPattern(b, m_ConstantInt(&stride)))
      return failure();

    if (stride.getSExtValue() != cols)
      return failure();

    auto loc = forOp.getLoc();
    // A GEMV pattern has been matched, replace this forOp with a
    // npu.mlp operation, with M = rows, and N = cols.
    //   <rows> x <rows, cols> ==> <cols>
    auto resType = cast<VectorType>(forOp.getResultTypes().front());

    // Load the filter vector from a pointer to global memory.
    auto filterType = VectorType::get(ArrayRef<int64_t>{rows*cols}, resType.getElementType());
    auto filterVec = rewriter.create<npu::MovOutToUBOp>(loc, filterType, baseV,
                                                        rewriter.getI32IntegerAttr(rows*cols));
    
    // Transpose and reshape the filter vector, since we use the 1D vector type,
    // so the result type is same as the input one.
    auto transposedVec = rewriter.create<npu::TransposeOp>(loc, filterType, filterVec,
                                                           rows, cols);
    
    auto reshapedVec = rewriter.create<npu::ReshapeFilterOp>(loc, filterType,
                                                             transposedVec,
                                                            /*N=*/rows,
                                                            /*C=*/1,
                                                            /*H=*/1,
                                                            /*W=*/cols);

    // Load the input vector from a pointer to global memory.
    auto inputType = VectorType::get(ArrayRef<int64_t>{rows}, resType.getElementType());
    auto inputVec = rewriter.create<npu::MovOutToUBOp>(loc, inputType, baseS,
                                                       rewriter.getI32IntegerAttr(rows));

    auto mlpOp = rewriter.create<npu::MlpOp>(loc, resType, inputVec, reshapedVec, rows, cols);
    
    // Check if the initArg of forOp is a zero vector, or not, add it on to the result
    // of MLP.
    auto initArg = forOp.getInitArgs().front();
    if (!matchPattern(initArg, m_AnyZeroFloat())) {
      rewriter.replaceOpWithNewOp<npu::VAddF32Op>(forOp, mlpOp.getRes(), initArg,
                                                  rewriter.getI32IntegerAttr(cols));
    } else {
      rewriter.replaceOp(forOp, mlpOp);
    }

    return success();
  }
}; 

class NPUOptimizationPass : 
    public PassWrapper<NPUOptimizationPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NPUOptimizationPass)

  NPUOptimizationPass() = default;
  NPUOptimizationPass(const NPUOptimizationPass& pass) : PassWrapper(pass) {}

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);

    patterns.add<NPUMlpPattern>(context);

    if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

}

std::unique_ptr<Pass> mlir::npu::createNPUOptimizationPass() {
  return std::make_unique<NPUOptimizationPass>();
}
