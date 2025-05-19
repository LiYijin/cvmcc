//===- NPUOptimization.cpp - NPU Level Optimizations --------===//
//
// This file implements some special optimizations on NPU Dialect.
//
//===----------------------------------------------------------------------===//

#include "NPU/NPUDialect.h"
#include "NPU/NPUUtils.h"
#include "NPU/Passes/Passes.h"
#include "polygeist/Passes/VectorToNPU.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"

#include <memory>
#include <optional>

#define GEN_PASS_CLASSES
#include "NPU/Passes/Passes.h.inc"

#define DEBUG_TYPE "npu-opt"

using namespace mlir;
using namespace npu;

namespace cl = llvm::cl;

// The purpose of this file is using some pattern-driven algorithms after
// vectorization, to raise a group of basic opraitons into a group of more
// complicated and more effient operations with same semantics.

namespace {

static cl::opt<bool>
    enableReductionMatcher("enable-reduction-matcher",
                           cl::desc("Enable to match vector reduction of NPU."),
                           cl::init(true));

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
    reduceInfo.iterNumber =
        upperBound.getSExtValue() - lowerBound.getSExtValue();
  } else if (auto addIOp = ub.getDefiningOp<arith::AddIOp>()) {
    APInt offset;
    if (addIOp.getLhs() == lb &&
        matchPattern(addIOp.getRhs(), m_ConstantInt(&offset))) {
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

  if (isa<npu::VFusionF32Op>(reduceInfo.op) &&
      cast<npu::VFusionF32Op>(reduceInfo.op).getKind() == "FUSION_FMA" &&
      reduceInfo.op->getOperand(2) == iterVal)
    return reduceInfo;

  return failure();
}

FailureOr<std::pair<Value, Value>> getAddrBaseAndOffset(Value ptr) {
  auto GEP = ptr.getDefiningOp<LLVM::GEPOp>();
  if (!GEP || GEP.getIndices().size() != 1 ||
      GEP.getDynamicIndices().size() != 1)
    return failure();

  Value offset = GEP.getDynamicIndices().front();
  Value base = GEP.getBase();

  while (!isa<IndexType>(offset.getType())) {
    auto defOp = offset.getDefiningOp();
    if (isa<UnrealizedConversionCastOp>(defOp) ||
        isa<arith::IndexCastOp>(defOp) || isa<emitc::CastOp>(defOp)) {
      offset = defOp->getOperand(0);
      continue;
    }
    return failure();
  }

  return std::make_pair(base, offset);
}

FailureOr<std::pair<Value, Value>> getAddrBaseAndOffset(memref::LoadOp loadOp) {
  auto indices = loadOp.getIndices();
  if (indices.size() != 1)
    return failure();
  return std::make_pair(loadOp.getMemRef(), indices.front());
}

FailureOr<std::pair<Value, Value>> matchVectorLoad(Value vec) {
  if (!isa<VectorType>(vec.getType()))
    return failure();
  if (auto movOutToUB = vec.getDefiningOp<npu::MovOutToUBOp>()) {
    return getAddrBaseAndOffset(movOutToUB.getSrcAddr());
  }
  return failure();
}

FailureOr<std::pair<Value, Value>> matchScalarLoad(Value val) {
  if (auto loadOp = val.getDefiningOp<LLVM::LoadOp>()) {
    return getAddrBaseAndOffset(loadOp.getAddr());
  }
  if (auto loadOp = val.getDefiningOp<memref::LoadOp>()) {
    return getAddrBaseAndOffset(loadOp);
  }
  return failure();
}

template <typename OpTy>
bool matchArithBinOp(Value value, Value &lhs, Value &rhs) {
  auto addIOp = value.getDefiningOp<OpTy>();
  if (!addIOp)
    return false;

  lhs = addIOp.getLhs();
  rhs = addIOp.getRhs();

  return true;
}

struct NPUMlpPattern : public RewritePattern {
  NPUMlpPattern(MLIRContext *context) : RewritePattern("scf.for", 1, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const final {
    auto forOp = dyn_cast<scf::ForOp>(op);
    auto loc = forOp.getLoc();

    // Step 1: try to match the reduction loop.
    auto reduceInfo = matchSerialReductionLoop(forOp);
    if (failed(reduceInfo))
      return failure();

    // Step 2: try to match the reduction FMA operation.
    auto fmaOp = cast<npu::VFusionF32Op>((*reduceInfo).op);

    auto lhs = fmaOp.getSrc0();
    auto rhs = fmaOp.getSrc1();

    auto cols = fmaOp.getNumSrcElems();
    auto rows = (*reduceInfo).iterNumber;

    // Step 3: the reduction op is `<src0> x <src1> + <src2>`
    //  - `<src2>` is the loop iterator, its value is result of FMA in previous
    //  iteration
    //  - `<src0>` is a row vector of the weight matrix, it was loaded from
    //  global memory
    //  - `<src1>` is a vector with same size of `<src0>`, note each item in
    //  this vector
    //     has the same value, which loaded from one slot of input vector on
    //     global memory.
    auto pairV = matchVectorLoad(lhs);
    auto pairS = matchScalarLoad(rhs);

    if (failed(pairV) || failed(pairS))
      return failure();

    auto [baseV, offsetV] = *pairV;
    auto [baseS, offsetS] = *pairS;

    auto i64Type = rewriter.getI64Type();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
    auto elemType = rhs.getType();

    // Step 4: Got the base address pointers of both input matrix and input
    // vector.
    //  The pattern of loading pointer of input matrix is like `%BASE_MATRIX[%IV
    //  * STRIDE + %OFFSET0]`, and the pattern for input vector is
    //  `%BASE_VECTOR[%IV + %OFFSET1]`, both `%OFFSET0` and `%OFFSET1` might be
    //  absent, so we should match above patterns, and replace %IV with
    //  lowerBound of the forOp, which might always be zero.
    auto inductor = forOp.getInductionVar();
    if (!isa<LLVM::LLVMPointerType>(baseS.getType()))
      baseS = rewriter
                  .create<UnrealizedConversionCastOp>(forOp.getLoc(), ptrType,
                                                      baseS)
                  .getResult(0);
    // Step 4.1: match the pointer to load input vector inside the loop.

    // If the offset expression equals to %IV, the pattern will be matched.
    // Otherwise, continue to match the offset.
    if (offsetS != inductor) {
      Value a, b;
      if (!matchArithBinOp<arith::AddIOp>(offsetS, a, b))
        return failure();

      if (a != inductor)
        std::swap(a, b);

      if (a != inductor)
        return failure();

      offsetS = rewriter.create<arith::AddIOp>(loc, forOp.getLowerBound(), b);
    } else {
      offsetS = forOp.getLowerBound();
    }

    if (isa<IndexType>(offsetS.getType()))
      offsetS = rewriter.create<arith::IndexCastOp>(loc, i64Type, offsetS);

    // Use `LLVM::GEPOp` to build the new offset value for input vector.
    baseS = rewriter.create<LLVM::GEPOp>(loc, ptrType, elemType, baseS,
                                         ValueRange{offsetS});

    // Step 4.2: match the pointer to load matrix inside the loop.

    // Firstly, try to match and peel the offset expression.
    Value a, b;
    if (matchArithBinOp<arith::AddIOp>(offsetV, a, b)) {
      if (a.getParentBlock() == forOp.getBody())
        std::swap(a, b);
      if (a.getParentBlock() == forOp.getBody())
        return failure();

      if (isa<IndexType>(a.getType()))
        a = rewriter.create<arith::IndexCastOp>(loc, i64Type, a);

      baseV = rewriter.create<LLVM::GEPOp>(loc, ptrType, elemType, baseV,
                                           ValueRange{a});
      offsetV = b;
    }

    // Then, match the pattern of `%IV * STRIDE`.
    if (!matchArithBinOp<arith::MulIOp>(offsetV, a, b))
      return failure();

    if (a != inductor)
      std::swap(a, b);

    APInt stride;
    if (a != inductor || !matchPattern(b, m_ConstantInt(&stride)))
      return failure();

    // The `STRIDE` must be equal to the vector size of the FMA op recognized
    // previously.
    if (stride.getSExtValue() != cols)
      return failure();

    // Create a new base pointer to load the matrix, using the lowerBound to
    // replace the inductor.
    offsetV = rewriter.create<arith::MulIOp>(loc, forOp.getLowerBound(), b);
    baseV = rewriter.create<LLVM::GEPOp>(loc, ptrType, elemType, baseV,
                                         ValueRange{offsetV});

    // A GEMV pattern has been matched, replace this forOp with a
    // `npu.mlp` operation, with M = rows, and N = cols.
    //   <rows> x <rows, cols> ==> <cols>
    auto resType = cast<VectorType>(forOp.getResultTypes().front());

    // Load the filter vector from a pointer to global memory.
    auto filterType = VectorType::get(ArrayRef<int64_t>{rows * cols},
                                      resType.getElementType());
    auto filterVec = rewriter.create<npu::MovOutToUBOp>(
        loc, filterType, baseV, rewriter.getI32IntegerAttr(rows * cols));

    // Transpose and reshape the filter vector, aka the input matrix.
    // This step is very important, because the filter of mlp and matmul
    // intrinsics on cambricon arch need a special memory layout.
    // Since we use 1D vector, the result and input should have the same type.
    auto transposedVec = rewriter.create<npu::TransposeOp>(
        loc, filterType, filterVec, rows, cols);

    auto reshapedVec =
        rewriter.create<npu::ReshapeFilterOp>(loc, filterType, transposedVec,
                                              /*N=*/rows,
                                              /*C=*/1,
                                              /*H=*/1,
                                              /*W=*/cols);

    // Load the input vector from a pointer to global memory.
    auto inputType =
        VectorType::get(ArrayRef<int64_t>{rows}, resType.getElementType());
    auto inputVec = rewriter.create<npu::MovOutToUBOp>(
        loc, inputType, baseS, rewriter.getI32IntegerAttr(rows));

    auto mlpOp = rewriter.create<npu::MlpOp>(loc, resType, inputVec,
                                             reshapedVec, rows, cols);

    // If initialized value is non-zero vector, add it onto the result of mlp.
    // TODO(wcao): Provide an optional `bias` operand for `npu.mlp`.
    auto initArg = forOp.getInitArgs().front();
    if (!matchPattern(initArg, m_AnyZeroFloat())) {
      rewriter.replaceOpWithNewOp<npu::VAddF32Op>(
          forOp, mlpOp.getRes(), initArg, rewriter.getI32IntegerAttr(cols));
    } else {
      rewriter.replaceOp(forOp, mlpOp);
    }

    return success();
  }
};

static int64_t getVectorSize() {
  if (auto env = ::getenv("POLYGEIST_VECTORIZE_SIZE")) {
    return ::atoi(env);
  }
  return 32; // Default warp size
}

static int64_t getBlockSize() {
  SmallVector<int> dim;
  auto blockSize = mlir::npu::getBlockSize(dim);
  if (failed(blockSize))
    return getVectorSize();

  return *blockSize;
}

static bool matchConstForOp(scf::ForOp forOp, int64_t &lb, int64_t &ub,
                            int64_t &step) {
  if (forOp.getNumResults() != 0)
    return false;

  auto cstStep = forOp.getConstantStep();
  if (!cstStep)
    return false;

  APInt lowerBound, upperBound;
  if (matchPattern(forOp.getLowerBound(), m_ConstantInt(&lowerBound)) &&
      matchPattern(forOp.getUpperBound(), m_ConstantInt(&upperBound))) {
    step = cstStep.value().getSExtValue();
    lb = lowerBound.getSExtValue();
    ub = upperBound.getSExtValue();
    return true;
  }
  return false;
}

/// This pattern was desgined to match CUDA warp-level reduction
/// using shared memory.
struct NPUVReductionPattern : public RewritePattern {
  NPUVReductionPattern(MLIRContext *context)
      : RewritePattern("scf.for", 1, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const final {
    auto vectorSize = getVectorSize();
    auto log2VectorSize = std::log2(vectorSize);
    auto blockSize = getBlockSize();

    // Step 1: match the outermost for loop, such as:
    // ```
    //    for (s = WARP_SIZE/2; s > 0; s >>= 1) { ... }
    // ```
    // after loop normalization:
    // ```
    //    for (i0 = 0; i0 < log2(WARP_SIZE); i0 += 1) {
    //        s = (WARP_SIZE/2) >> i0;
    //        ...
    //    }
    // ```
    auto outerLoop = dyn_cast<scf::ForOp>(op);
    int64_t step, ub, lb;
    if (!matchConstForOp(outerLoop, lb, ub, step) || step != 1 || lb != 0 ||
        ub != log2VectorSize)
      return failure();

    Value i0 = outerLoop.getInductionVar();

    // Step 2: try to match the inner loop, the iterator is threadId.
    // ```
    //    for (i1 = 0; i1 < BLOCK_SIZE; i1++) { ... }
    // ```
    SmallVector<scf::ForOp> innerLoops;
    outerLoop.getBody()->walk(
        [&](scf::ForOp forOp) { innerLoops.push_back(forOp); });

    if (innerLoops.size() != 1)
      return failure();

    if (!matchConstForOp(innerLoops.front(), lb, ub, step) || step != 1 ||
        lb != 0 || ub != blockSize)
      return failure();

    SmallVector<Operation *> innerOps;
    for (auto &op : innerLoops.front().getBody()->without_terminator())
      innerOps.push_back(&op);

    // Step 3: try to match the if conditional operation:
    // ```
    //    for (i1 = 0; i1 < BLOCK_SIZE; i1++) {
    //      if (laneId < s) { ... }
    //    }
    // ```
    if (innerOps.size() == 0 || !isa<emitc::IfOp, scf::IfOp>(innerOps.back()) ||
        innerOps.back()->getNumResults() != 0 ||
        innerOps.back()->getNumRegions() != 2) {
      return failure();
    }

    auto ifOp = innerOps.back();
    auto &thenBlock = ifOp->getRegion(0).front();

    if (!ifOp->getRegion(1).empty() &&
        ifOp->getRegion(1).front().getOperations().size() > 1)
      return failure();

    auto cond = ifOp->getOperand(0);
    auto i1 = innerLoops.front().getInductionVar();

    // Step 4.1: match the lhs and rhs of condition expr,
    // the lhs is `laneId`, rhs is casted from `s`.
    Value cmpL, cmpR;
    arith::CmpIPredicateAttr predicate;
    if (!matchPattern(cond, m_Op<arith::CmpIOp>(matchers::m_Any(&cmpL),
                                                matchers::m_Any(&cmpR))) ||
        !matchPattern(cond, m_Attr<>("predicate", &predicate)) ||
        predicate.getValue() != arith::CmpIPredicate::ult)
      return failure();

    APInt icst;
    Value threadId;

    // Step 4.2: match `laneId`, which has two forms, one is `i1 % WARP_SIZE`
    // the other one is `i1 & (WARP_SIZE-1)` iff `WARP_SIZE` is power of 2.
    {
      Value rhs;

      if ((!matchPattern(cmpL, m_Op<arith::RemSIOp>(matchers::m_Any(&threadId),
                                                    matchers::m_Any(&rhs))) &&
          !matchPattern(cmpL, m_Op<arith::RemUIOp>(matchers::m_Any(&threadId),
                                                    matchers::m_Any(&rhs)))) ||
          !matchPattern(rhs, m_ConstantInt(&icst)) ||
          icst.getSExtValue() != vectorSize) {
        
        if ((1 << (unsigned)log2VectorSize) != vectorSize)
          return failure();
        
        if (!matchPattern(cmpL, m_Op<arith::AndIOp>(matchers::m_Any(&threadId),
                                                    matchers::m_Any(&rhs))) ||
            !matchPattern(rhs, m_ConstantInt(&icst)) ||
            icst.getSExtValue() != (vectorSize - 1))
          return failure();
      }

      if (!matchPattern(threadId, m_Op<arith::IndexCastOp>(matchers::m_Val(i1))))
        return failure();
    }

    // Step 4.3: match `s`, which equals `WARP_SIZE/2 >> i0`.
    Value shrL, shrR;
    if (!matchPattern(cmpR, m_Op<arith::ShRUIOp>(matchers::m_Any(&shrL),
                                                 matchers::m_Any(&shrR))) ||
        !matchPattern(shrL, m_ConstantInt(&icst)) ||
        icst.getSExtValue() != vectorSize / 2 ||
        !matchPattern(shrR, m_Op<arith::IndexCastOp>(matchers::m_Val(i0))))
      return failure();

    // Step 5: match the ops inside if condition.
    auto *lastOp = thenBlock.back().getPrevNode();
    if (auto storeOp = dyn_cast<memref::StoreOp>(lastOp)) {
      // Step 5.1: the last op of then block is a memref.store,
      // the value is a scalar, with type f32.
      auto valueToStore = storeOp.getValueToStore();
      auto memref = storeOp.getMemRef();
      auto indices = storeOp.getIndices();
      if (indices.size() != 1 || indices[0] != i1)
        return failure();

      // The memref must be a pointer to GPU shared memory space.
      if (storeOp.getMemRefType().getMemorySpaceAsInt() != 5)
        return failure();

      if (auto defOp = valueToStore.getDefiningOp()) {
        // Step 5.2: try to find the producer of the value to store,
        // which used to determine the kind of reduction operation.
        // Only `reduce_max` and `reduce_sum` are supported now.
        if (!isa<arith::AddFOp>(defOp) && !isa<emitc::AddOp>(defOp) &&
            !isa<arith::MaximumFOp, arith::MaxNumFOp>(defOp) &&
            !isa<arith::MinimumFOp, arith::MinNumFOp>(defOp))
          return failure();

        // Step 5.3: try to match the operators of reduce op,
        // both of operands are produced by `memref.load` and
        // the loading base address should be same with the last
        // `memref.store`. And the offset of lhs should
        // also be equal to the offset of store op.
        auto lhs = defOp->getOperand(0);
        auto rhs = defOp->getOperand(1);

        auto loadLhs = lhs.getDefiningOp<memref::LoadOp>();
        auto loadRhs = rhs.getDefiningOp<memref::LoadOp>();

        if (!loadLhs || !loadRhs || loadLhs.getMemRef() != memref ||
            loadRhs.getMemref() != memref || loadLhs.getIndices().size() != 1 ||
            loadRhs.getIndices().size() != 1 ||
            loadLhs.getIndices().front() != indices.front())
          return failure();

        // Step 5.4: match the offset of rhs' loading address should be `landId
        // + s`.
        auto index = loadRhs.getIndices().front();

        if (!matchPattern(index,
                          m_Op<arith::IndexCastOp>(matchers::m_Any(&lhs))) ||
            !matchPattern(lhs, m_Op<arith::AddIOp>(matchers::m_Val(threadId),
                                                   matchers::m_Val(cmpR))))
          return failure();

        // The warp-reduction has been matched, now we can
        // replace these nested loops with a vector reduction op.
        StringRef kind = "sum";
        if (isa<arith::MaximumFOp, arith::MaxNumFOp>(defOp))
          kind = "max";
        else if (isa<arith::MinimumFOp, arith::MinNumFOp>(defOp))
          kind = "min";

        // By now, we can only solve the case when `blockSize` equals
        // to `vectorSize`.
        // TODO(wcao): Otherwise, we should do vector-reductions for
        // `blockSize/vectorSize` times, and store each result back.
        if (blockSize != vectorSize)
          return failure();

        auto loc = outerLoop.getLoc();
        auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 6);
        auto elemType = loadLhs.getType();

        auto inputAddr =
            rewriter.create<UnrealizedConversionCastOp>(loc, ptrType, memref)
                .getResult(0);

        auto offset = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getI64IntegerAttr(0));
        inputAddr = rewriter.create<LLVM::GEPOp>(loc, ptrType, elemType,
                                                 inputAddr, ValueRange{offset});

        auto input = rewriter.create<npu::MovUBToUBReadOp>(
            loc, VectorType::get(ArrayRef<int64_t>{blockSize}, elemType),
            inputAddr, blockSize);

        auto scalar = rewriter.create<npu::VReduceF32Op>(loc, elemType, input,
                                                         blockSize, kind);

        IRMapping mapper;
        mapper.map(i1, rewriter.create<arith::ConstantOp>(
                           loc, rewriter.getIndexAttr(0)));
        mapper.map(valueToStore, scalar);

        rewriter.clone(*storeOp.getOperation(), mapper);
        rewriter.eraseOp(outerLoop);

        return success();
      }
    }
    return failure();
  }
};

struct NPULoadEliminationPattern : public RewritePattern {
  NPULoadEliminationPattern(MLIRContext *context)
      : RewritePattern("memref.load", 1, context) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const final {
    auto loadOp = dyn_cast<memref::LoadOp>(op);
    if (!loadOp)
      return failure();

    if (auto storeOp =
            dyn_cast_or_null<memref::StoreOp>(loadOp->getPrevNode())) {
      auto memref = loadOp.getMemRef();
      auto indices = loadOp.getIndices();

      if (memref == storeOp.getMemRef() && indices == storeOp.getIndices()) {
        // This load is immediately following a store with the same address, so
        // we can replace this operation directly using the value to store.
        rewriter.replaceOp(loadOp, storeOp.getValueToStore());
        return success();
      }
    }

    return failure();
  }
};

struct NPUOptimizationPass
    : public NPUOptimizationBase<NPUOptimizationPass> {

  void runOnOperation() override {
    MLIRContext *context = &getContext();

    // Step 1: Raise special ops using a pattern-driven based method.
    {
      RewritePatternSet patterns(context);

      patterns.add<NPUMlpPattern>(context);

      if (enableReductionMatcher)
        patterns.add<NPUVReductionPattern>(context);

      patterns.add<NPULoadEliminationPattern>(context);

      if (failed(applyPatternsAndFoldGreedily(getOperation(),
                                              std::move(patterns))))
        signalPassFailure();
    }

    // Step 2: Do common optimizations, delete all unused operations as more as
    // possible.
    {
      mlir::PassManager mypm(context);

      mypm.addPass(mlir::createCanonicalizerPass());
      mypm.addPass(mlir::createCSEPass());

      if (mlir::failed(mypm.run(getOperation()))) {
        signalPassFailure();
      }
    }

    LLVM_DEBUG(llvm::dbgs() << "\nAfter npu pattern-driven optimizations:\n";
               getOperation()->print(llvm::dbgs());
               llvm::dbgs() << "End of dump.\n\n");

    // Step 3: Collect all WRITE-ONLY local UB buffers, and eliminate all store
    // ops related on those buffers.
    {
      getOperation()->walk([&](npu::AllocaOp allocaOp) {
        SetVector<Operation *> forwardSlice;
        bool isWriteOnly = true;

        LLVM_DEBUG(llvm::dbgs() << "\nTry to eliminate write-only alloca buffer:\n\n";
                     allocaOp->print(llvm::dbgs());
                     llvm::dbgs() << "\n");

        getForwardSlice(allocaOp.getOperation(), &forwardSlice);

        for (auto op : forwardSlice) {
          if (isa<memref::LoadOp>(op) || isa<LLVM::LoadOp>(op) ||
              isa<npu::MovUBToUBReadOp>(op)) {
            isWriteOnly = false;

            LLVM_DEBUG(llvm::dbgs() << "  find a read op of current alloca: ";
                       op->print(llvm::dbgs());
                      llvm::dbgs() << "\n  skipping this alloca...\n\n");
            break;
          }
        }

        if (isWriteOnly) {
          LLVM_DEBUG(llvm::dbgs() << "  no reading op found for this alloca!\n");

          for (auto op : forwardSlice) {
            if (isa<memref::StoreOp>(op) || isa<npu::MovUBToUBWriteOp>(op) ||
                isa<LLVM::StoreOp>(op)) {
              LLVM_DEBUG(llvm::dbgs() << "  try to eliminate written op: ";
                         op->print(llvm::dbgs());
                         llvm::dbgs() << "\n");
              op->erase();
            }
          }
        }
      });
    }

    // Final Step: Convert all illegal ops into emitc as possible.
    {
      auto &context = getContext();
      ConversionTarget target(context);
      RewritePatternSet patterns(&context);

      TypeConverter converter;
      converter.addConversion([](Type type) {return type;});

      target.addIllegalDialect<math::MathDialect>();
      // target.addIllegalDialect<arith::ArithDialect>();

      target.addLegalDialect<emitc::EmitCDialect>();
      target.addLegalDialect<npu::NPUDialect>();

      populateLowerToEmitCPatterns(patterns, context, converter);

      if (failed(applyPartialConversion(getOperation(), target, std::move(patterns)))) {
        signalPassFailure();
      }
    }

    LLVM_DEBUG(llvm::dbgs() << "\n\nAfter write-only buffers elimination:\n\n";
               getOperation()->print(llvm::dbgs());
               llvm::dbgs() << "End of dump.\n\n");
  }
};

} // namespace

std::unique_ptr<Pass> mlir::npu::createNPUOptimizationPass() {
  return std::make_unique<NPUOptimizationPass>();
}
