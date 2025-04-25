//===- ConverPolygeistToNPU.cpp - Convert Polygeist to NPU Dialect --------===//
//
// This file implements the conversion of the Polygeist dialect to the NPU
// dialect. The path is divided into 3 steps:
// Memref, gpu -> vector -> npu
// TODO: This pass should be split into 2 passes as said above.
//
//===----------------------------------------------------------------------===//
#include "PassDetails.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"

#include "mlir/IR/Dominance.h"
// #include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
// #include "mlir/Transforms/GreedyPatternRewriteDriver.h"
// #include "polygeist/Passes/Passes.h"
#include "mlir/Support/LLVM.h"
// #include "mlir/Target/LLVMIR/Import.h"
// #include "mlir/Dialect/DLTI/DLTI.h"
// #include "mlir/Conversion/LLVMCommon/TypeConverter.h"
// #include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
// #include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
// #include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
// #include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
// #include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
// #include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"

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

#include "polygeist/Dialect.h"
#include "NPU/NPUDialect.h"
#include "polygeist/Passes/VectorToNPU.h"
#include "polygeist/Passes/GPUNPULowering.h"
#include "NPU/MyDebug.h"
#include "NPU/NPUUtils.h"
#include <queue>
#include <cassert>

using namespace mlir;
using namespace polygeist;
using namespace vector;

namespace {
struct ConvertPolygeistToNPUPass
    : public ConvertPolygeistToNPUBase<ConvertPolygeistToNPUPass> {
  ConvertPolygeistToNPUPass(unsigned vectorizeSize) {this->vectorizeSize = vectorizeSize;}
  DenseMap<Value, Value> valueVectorMap;
  std::vector<Operation *> toEraseOps;
  void runOnOperation() override;
  Operation *vectorizeMemrefLoad(memref::LoadOp loadOp);
  Operation *vectorizeLLVMLoad(LLVM::LoadOp loadOp);
  Operation *vectorizeMemrefStore(memref::StoreOp storeOp);
  Operation *vectorizeLLVMStore(LLVM::StoreOp storeOp);
  Operation *vectorGeneralOp(Operation *op);
  Operation *vectorFuncCallOp(func::CallOp funcCallOp);
  Operation *vectorizeOneOperation(Operation *op);
  Value vectorizeOperand(Value operand);
  void mapValuesToVectorizedValues(Operation *op, Operation *newOp);
  void insertMap(Operation *op, Operation *newOp);
  void wrapvectoriedBlockWithScfFor(gpu::GPUFuncOp gpuFunc);
  void convertScfParallelToScfFor(gpu::GPUFuncOp gpuFunc);
  scf::ForOp replaceOldScfForWithNewIterArgs(scf::ForOp oldForOp, ArrayRef<Value> newIterArgs);
  void convertToLLVM();
  void convertModule(ModuleOp m);
  bool shouldVectorize(Operation *op);
  bool shouldVectorizeMemrefLoadOp(memref::LoadOp loadOp);
  bool opARelatedWithValueB(Operation *opA, Value valueB) const;
};
} // namespace


void ConvertPolygeistToNPUPass::insertMap(Operation *op, Operation *newOp) {
  toEraseOps.push_back(op);
  mapValuesToVectorizedValues(op, newOp);
}

void ConvertPolygeistToNPUPass::mapValuesToVectorizedValues(Operation *op,
                                                            Operation *newOp) {
  for (auto resultTuple :
       llvm::zip(op->getResults(), newOp->getResults())) {
    auto oldResult = std::get<0>(resultTuple);
    auto newResult = std::get<1>(resultTuple);
    valueVectorMap[oldResult] = newResult;
  }
}

bool ConvertPolygeistToNPUPass::opARelatedWithValueB(Operation *opA,
                                                     Value valueB) const {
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

namespace {
  bool isLoopInvariant(Value val, mlir::LoopLikeOpInterface loop) {
    if (loop.isDefinedOutsideOfLoop(val))
      return true;
  
    auto defOp = val.getDefiningOp();
    if (!defOp) {
      return val.getParentRegion() != loop.getLoopRegions().front();
    }
    
    if (defOp->hasTrait<OpTrait::ConstantLike>())
      return true;
    
    if (llvm::all_of(defOp->getOperands(), [&](Value operand) {
      return isLoopInvariant(operand, loop);
    })) return true;
  
    return false;
  }
  
  bool isLoopInvariant(Value val) {
    auto scfPar = val.getParentRegion()->getParentOfType<scf::ParallelOp>();
    assert(scfPar != nullptr);
    return isLoopInvariant(val, cast<LoopLikeOpInterface>(scfPar.getOperation()));
  }
  }

// Actually, I haven’t figured out how to generally identify the situation where
// `memref.load` needs to be converted to `llvm.load` + ``vector.broadcast`. Now
// it's in the form of pattern matching, for softmax's case:
//    tid = threadIdx.x;
//    lane = tid % 32;
//    offset = tid - lane;
//    index_offset = arith.index_cast(offset);
//    memref.load %addr[%index_offset]
// and in the above softmax case, the %addr is allocated by `memref.alloca`,
// this feature is also part of pattern matching.
bool ConvertPolygeistToNPUPass::shouldVectorizeMemrefLoadOp(
    memref::LoadOp loadOp) {
  // Check if the loadOp's offset is a arith.index_cast.
  // if (loadOp.getIndices().size() != 1) {
  //   // Here report error, just because I haven't met this situation, I need to
  //   // know and check the case if it exists.
  //   ICT_ERROR("ConvertPolygeistToNPU:shouldVectorizeMemrefLoadOp(): "
  //             "loadOp.getIndices().size() != 1\n");
  //   exit(-1);
  // }

  // Scalar loading is loop invariant, just broadcast it as a vector.
  if (loadOp.getIndices().size() == 0)
    return false;

  for (auto index : loadOp.getIndices().drop_back()) {
    if (!isLoopInvariant(index)) {
      // Here report error, since we could only vectorize the outer-most
      // dimension, so the inner dimensions, if any exist, should all be
      // loop invariant!!
      ICT_ERROR("ConvertPolygeistToNPU:shouldVectorizeMemrefLoad(): "
                "inner indices of loadOp must be loop invariant!\n");
      exit(-1);
    }
  }

  auto index = loadOp.getIndices().back();
  CHECK_NULLPTR(index);
  auto indexOp = index.getDefiningOp();
  if (!indexOp) {
    // Index may be block argument, do not match the pattern, should vectorize,
    // return true.
    return !isLoopInvariant(index);
  }
  if (arith::IndexCastOp indexCastOp = dyn_cast<arith::IndexCastOp>(indexOp)) {
    // Check if the indexCastOp's operand is result of arith.subi
    if (arith::SubIOp subiOp =
            dyn_cast<arith::SubIOp>(indexCastOp.getIn().getDefiningOp())) {
      // Check if the subiOp's operands are both related with the scf.parallel's
      // iv.
      // Note: Now, we assume that the code segment in the program has only
      // one layer of scf.parallel.
      auto parentScfParallelOp = loadOp->getParentOfType<scf::ParallelOp>();
      CHECK_NULLPTR(parentScfParallelOp);
      auto grandParentScfParallelOp =
          parentScfParallelOp->getParentOfType<scf::ParallelOp>();
      if (grandParentScfParallelOp != nullptr) {
        ICT_ERROR("ConvertPolygeistToNPU:shouldVectorizeMemrefLoadOp(): "
                  "grandParentScfParallelOp != nullptr\n");
        exit(-1);
      }

      // get subiOp's 2 operands.
      auto subiOpLhs = subiOp.getLhs();
      auto subiOpRhs = subiOp.getRhs();

      auto lhsOp = subiOpLhs.getDefiningOp();
      auto rhsOp = subiOpRhs.getDefiningOp();
      CHECK_NULLPTR(lhsOp);
      CHECK_NULLPTR(rhsOp);

      // get parentScfParallelOp's iv.
      auto parentScfParallelOpIvs = parentScfParallelOp.getInductionVars();
      if (parentScfParallelOpIvs.size() != 1) {
        // Now, we assume that the scf.parallel in the program has only one iv.
        // i.e. there is no dependency between iterations of scf.parallel.
        ICT_ERROR("ConvertPolygeistToNPU:shouldVectorizeMemrefLoadOp(): "
                  "parentScfParallelOpIvs.size() != 1\n");
        exit(-1);
      }
      auto parentScfParallelOpIv = parentScfParallelOpIvs[0];

      // Check if the subiOp's operands are both related with the scf.parallel's
      // iv.
      if (opARelatedWithValueB(lhsOp, parentScfParallelOpIv) &&
          opARelatedWithValueB(rhsOp, parentScfParallelOpIv)) {
        // Match the pattern, return false: should not vectorize.
        return false;
      }
    }
  }

  return true;
}


Operation *ConvertPolygeistToNPUPass::vectorizeLLVMLoad(LLVM::LoadOp loadOp) {
  OpBuilder builder(loadOp);
  builder.setInsertionPointAfter(loadOp);

  auto loc = loadOp.getLoc();
  auto elementType = loadOp.getType();
  auto vectorType = VectorType::get({vectorizeSize}, elementType);
  auto addr = loadOp.getAddr();

  if (isLoopInvariant(addr)) {
    auto vectorBroadcastOp = builder.create<vector::BroadcastOp>(loc, vectorType, loadOp.getResult());

    // insertMap(loadOp, vectorBroadcastOp);
    loadOp->replaceUsesWithIf(vectorBroadcastOp->getResults(), [&](auto &operand) {
      return !isa<vector::BroadcastOp>(operand.getOwner());
    });
    return vectorBroadcastOp;
  }

  SmallVector<int64_t> shape{ShapedType::kDynamic};

  Value memref = builder.create<polygeist::Pointer2MemrefOp>(loc,
      MemRefType::get(shape, elementType), addr);

  Value zero = builder.create<arith::ConstantOp>(loc, builder.getIndexAttr(0));
  auto permutationMap = AffineMap::getMultiDimIdentityMap(1, builder.getContext());
  auto newLoadOp = builder.create<vector::TransferReadOp>(
      loadOp.getLoc(), vectorType, memref,
      ValueRange{zero}, permutationMap);

  insertMap(loadOp, newLoadOp);
  loadOp.replaceAllUsesWith(newLoadOp.getResult());
  return newLoadOp;
}

Operation *ConvertPolygeistToNPUPass::vectorizeMemrefLoad(memref::LoadOp loadOp) {
  // FIXME(wcao): Only support to vectorize the float32 operations now.
  if (!shouldVectorize(loadOp) || !loadOp.getResult().getType().isF32()) {
    // using scalar operation: remain memref.load
    ICT_DEBUG("ConvertPolygeistToNPU:vectorizeMemrefLoad(): loadOp is in a "
              "reduction pattern, should not vectorize.\n");
    return loadOp;
  }

  ICT_DEBUG("ConvertPolygeistToNPU:vectorizeMemrefLoad(): process loadOp: \n");
  loadOp.dump();
  ICT_DEBUG(
      "ConvertPolygeistToNPU:vectorizeMemrefLoad(): process loadOp: end\n");

  bool shouldVec = shouldVectorizeMemrefLoadOp(loadOp);
  if (!shouldVec) {
    // memref.load
    // ->
    // memref.load + vector.broadcast
    ICT_DEBUG("ConvertPolygeistToNPU:vectorizeMemrefLoad(): memref.load in a "
              "vector is access the same address, should not vectorize.\n");
    OpBuilder builder(loadOp);
    builder.setInsertionPoint(loadOp);
    auto loc = loadOp.getLoc();
    auto memrefType = loadOp.getMemRefType();
    auto elementType = memrefType.getElementType();
    auto vectorType = VectorType::get({vectorizeSize}, elementType);

    // clone the loadop to newLoadOp.
    // Because after clone, the replace of old loadOp will be easier.
    auto newLoadOp = builder.create<memref::LoadOp>(loc, loadOp.getMemRef(),
                                                    loadOp.getIndices());

    auto vectorBroadcastOp = builder.create<vector::BroadcastOp>(
        loc, vectorType, newLoadOp.getResult());
    insertMap(loadOp, vectorBroadcastOp);
    loadOp.replaceAllUsesWith(vectorBroadcastOp.getVector());
    return vectorBroadcastOp;
  }

  // Process the memref.load vectorization.

  OpBuilder builder(loadOp);
  builder.setInsertionPoint(loadOp);
  MemRefType memrefType = loadOp.getMemRefType();
  Type elementType = memrefType.getElementType();
  // Check if the memref type is already a vector type, if not, convert it.
  if (!elementType.isa<VectorType>()) {
    // Assuming single element vectorization for simplicity.
    auto vectorType = VectorType::get({vectorizeSize}, elementType);
    auto permutationMap = AffineMap::getMultiDimIdentityMap(
        loadOp.getIndices().size(), builder.getContext());
    auto newLoadOp = builder.create<vector::TransferReadOp>(
        loadOp.getLoc(), vectorType, loadOp.getMemRef(),
        loadOp.getIndices(), permutationMap);
    
    insertMap(loadOp, newLoadOp);
    loadOp.replaceAllUsesWith(newLoadOp.getResult());
    return newLoadOp;
  }
  ICT_ERROR("ConvertPolygeistToNPU: memref.load: memref type is already a "
            "vector type! Should not reach here!\n");
  exit(-1);
}

Operation *ConvertPolygeistToNPUPass::vectorizeMemrefStore(memref::StoreOp storeOp) {
  if(!shouldVectorize(storeOp)) {
    ICT_DEBUG("ConvertPolygeistToNPU:vectorizeMemrefStore(): storeOp is in a "
              "reduction pattern, should not vectorize.\n");
    return storeOp;
  }

  MemRefType memrefType = storeOp.getMemRefType();
  Type elementType = memrefType.getElementType();

  OpBuilder builder(storeOp);
  builder.setInsertionPoint(storeOp);

  if (memrefType.getMemorySpaceAsInt() == 5 &&
      memrefType.hasStaticShape() &&
      memrefType.getNumElements() == 1) {

    auto valueToStore = storeOp.getValueToStore();
    if (isa<VectorType>(valueToStore.getType())) {
      OpBuilder builder(storeOp);
      valueToStore = builder.create<vector::ExtractOp>(storeOp.getLoc(), valueToStore, 0);
      storeOp->getOpOperand(0).set(valueToStore);
    }
    return storeOp;
  }

  Value vectorValueToStore = vectorizeOperand(storeOp.getValueToStore());
  if(!(vectorValueToStore.getType().isa<VectorType>())) {
    ICT_ERROR("ConvertPolygeistToNPU:vectorizeMemrefStore(): "
              "vectorValueToStore should be vector type!\n");
    exit(-1);
  }
  
  // Check if the memref type is already a vector type, if not, convert it.
  if (!elementType.isa<VectorType>()) {
    // Assuming single element vectorization for simplicity.
    // auto vectorType = VectorType::get({vectorizeSize}, elementType);
    auto permutationMap = AffineMap::getMultiDimIdentityMap(
        storeOp.getIndices().size(), builder.getContext());
    auto newStoreOp = builder.create<vector::TransferWriteOp>(
        storeOp.getLoc(), vectorValueToStore, storeOp.getMemRef(),
        storeOp.getIndices(), permutationMap);
    insertMap(storeOp, newStoreOp);
    return newStoreOp;
  }
  ICT_ERROR("ConvertPolygeistToNPU: memref.store: memref type is already a "
            "vector type! Should not reach here!\n");
  exit(-1);
}

Operation *ConvertPolygeistToNPUPass::vectorizeLLVMStore(LLVM::StoreOp storeOp) {
  OpBuilder builder(storeOp);
  builder.setInsertionPointAfter(storeOp);

  auto loc = storeOp.getLoc();
  auto elementType = storeOp.getValue().getType();
  
  auto vectorType = dyn_cast_or_null<VectorType>(elementType);
  if (!vectorType)
    vectorType = VectorType::get({vectorizeSize}, elementType);
  auto addr = storeOp.getAddr();

  if (!isLoopInvariant(addr)) {
    Value vector = storeOp.getValue();
    if (!isa<VectorType>(elementType))
      vector = builder.create<vector::BroadcastOp>(loc, vectorType, storeOp.getValue());

    SmallVector<int64_t> shape{ShapedType::kDynamic};

    Value memref = builder.create<polygeist::Pointer2MemrefOp>(loc,
        MemRefType::get(shape, vectorType.getElementType()), addr);
    Value zero = builder.create<arith::ConstantOp>(loc, builder.getIndexAttr(0));
    auto permutationMap = AffineMap::getMultiDimIdentityMap(1, builder.getContext());

    auto newStoreOp = builder.create<vector::TransferWriteOp>(
        storeOp.getLoc(), vector, memref, ValueRange{zero}, permutationMap);
    
    storeOp->erase();
    return newStoreOp;
  }

  return storeOp;
}

scf::ForOp
ConvertPolygeistToNPUPass::replaceOldScfForWithNewIterArgs(scf::ForOp oldForOp,
                                                           ArrayRef<Value> newIterArgs) {
  OpBuilder builder(oldForOp);
  builder.setInsertionPoint(oldForOp);
  auto loc = oldForOp.getLoc();
  auto iv = oldForOp.getInductionVar();
  auto ivType = iv.getType();
  Value lowerBound = oldForOp.getLowerBound();
  Value upperBound = oldForOp.getUpperBound();
  Value step = oldForOp.getStep();
  auto newForOp =
      builder.create<scf::ForOp>(loc, lowerBound, upperBound, step, newIterArgs);
  builder.setInsertionPointToStart(newForOp.getBody());
  // TODO: there may be 1 more yield op, if so, delete.
  newForOp.getBody()->getOperations().splice(
      newForOp.getBody()->begin(), oldForOp.getBody()->getOperations());
  iv.replaceAllUsesWith(newForOp.getInductionVar());

  // if (oldForOp.getRegionIterArgs().size() != 1) {
  //   ICT_ERROR("ConvertPolygeistToNPUPass::replaceOldScfForWithNewIterArg(): "
  //             "oldForOp.getRegionIterArgs().size() != 1\n");
  //   exit(-1);
  // }

  for (auto [idx, oldBlockIterArg] : llvm::enumerate(oldForOp.getRegionIterArgs())) {
    oldBlockIterArg.replaceAllUsesWith(newForOp.getRegionIterArg(idx));
  }

  // if (oldForOp.getResults().size() != 1 || newForOp.getResults().size() != 1) {
  //   ICT_ERROR("ConvertPolygeistToNPUPass::replaceOldScfForWithNewIterArg(): "
  //             "oldForOp.getResults().size() != 1 || "
  //             "newForOp.getResults().size() != 1\n");
  //   exit(-1);
  // }

  for (auto oldForOpResult : oldForOp.getResults()) {
    auto i = oldForOpResult.getResultNumber();
    oldForOpResult.replaceAllUsesWith(newForOp.getResult(i));
  }

  oldForOp.erase();

  return newForOp;
}

// Note: This function may create a new for! Should care about other things
// using the old for, such as some builder's insertion point: it may use the old
// for's block.
Value ConvertPolygeistToNPUPass::vectorizeOperand(Value operand) {
  if(operand.getType().isa<VectorType>()) {
    return operand;
  }
  if(valueVectorMap.count(operand)) {
    return valueVectorMap[operand];
  } else {
    Operation *definingOp = operand.getDefiningOp();
    if(!definingOp) {
      // check if the operand is block argument.
      if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
        // change the block argument to another op.
        auto block = blockArg.getOwner();
        CHECK_NULLPTR(block);

        auto parentOp = block->getParentOp();
        CHECK_NULLPTR(parentOp);

        if(auto scfForOp = dyn_cast<scf::ForOp>(parentOp)) {
          // is scf.for's block argument.
          // auto forthOperand = scfForOp->getOperand(3);
          // CHECK_NULLPTR(forthOperand);
          // mlir::Value vectorizedForthOperand;
          // if (!valueVectorMap.count(forthOperand)) {
          //   vectorizedForthOperand = vectorizeOperand(forthOperand);
          // } else {
          //   vectorizedForthOperand = valueVectorMap[forthOperand];
          // }
          // scf::ForOp newForOp =
          //     replaceOldScfForWithNewIterArg(scfForOp, vectorizedForthOperand);
          // return newForOp.getRegionIterArg(0);

          auto iterOperands = llvm::to_vector<>(scfForOp->getOperands().drop_front(3));
          assert(iterOperands.size() > 0);
          
          auto vectorizedIterOperands = llvm::map_to_vector(iterOperands, [&](Value operand) {
            if (!valueVectorMap.count(operand)) {
              return vectorizeOperand(operand);
            } else {
              return valueVectorMap[operand];
            }
          });

          scf::ForOp newForOp =
              replaceOldScfForWithNewIterArgs(scfForOp, vectorizedIterOperands);
          return newForOp.getBody()->getArgument(blockArg.getArgNumber());

        } else if(auto gpuFuncOp = dyn_cast<gpu::GPUFuncOp>(parentOp)) {
          // is gpu.func's block argument, i.e. is function argument.
          // TODO: Actually, the function argument has no relation with tid, so
          // it does not need to be vectorized(i.e. can return the origin
          // operand), but here we use a rough vectorization strategy. 
          // broadcast the function argument to a vector.
          ICT_DEBUG("ConvertPolygeistToNPUPass::vectorizeOperand(): "
                    "block argument in gpu.func\n");
          ICT_DEBUG("current operand: ");
          operand.dump();

          OpBuilder builder(operand.getContext());
          // set insert pointer to the gpuFuncOp's entry block.
          builder.setInsertionPointToStart(&gpuFuncOp.getBody().front());
          auto loc = operand.getLoc();
          auto vectorType = VectorType::get({vectorizeSize}, operand.getType());
          auto broadCastOp = builder.create<vector::BroadcastOp>(loc, vectorType, operand);
          valueVectorMap[operand] = broadCastOp->getResults()[0];
          broadCastOp.dump();
          return broadCastOp;
        } else {
          ICT_ERROR("ConvertPolygeistToNPUPass::vectorizeOperand(): "
                    "block argument not in scf.for or gpu.func\n");
          exit(-1);
        }
      }
    }
    // if not block argument, and definingOp is null, then report error.
    CHECK_NULLPTR(definingOp);
    // if(auto arithConstantOp = dyn_cast<arith::ConstantOp>(definingOp)) {
    if (isa<arith::ConstantOp>(definingOp) || !shouldVectorize(definingOp)) {
      // build a vector.broadcast op
      OpBuilder builder(definingOp);
      builder.setInsertionPointAfter(definingOp);
      auto loc = definingOp->getLoc();
      auto vectorType = VectorType::get({vectorizeSize}, operand.getType());
      auto broadCastOp = builder.create<vector::BroadcastOp>(loc, vectorType, operand);
      // insert to velueVectorMap.
      mapValuesToVectorizedValues(definingOp, broadCastOp);
      return broadCastOp;
    } else if (auto ifOp = dyn_cast<scf::IfOp>(definingOp)) {
      auto thenYieldOp = dyn_cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
      auto elseYieldOp = dyn_cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());

      assert(thenYieldOp && elseYieldOp);

      for (auto [i, v] : llvm::enumerate(thenYieldOp->getOperands())) {
        auto vecOperand = vectorizeOperand(v);
        thenYieldOp->setOperand(i, vecOperand);
        ifOp->getOpResult(i).setType(vecOperand.getType());
      }
      for (auto [i, v] : llvm::enumerate(elseYieldOp->getOperands())) {
        auto vecOperand = vectorizeOperand(v);
        elseYieldOp->setOperand(i, vecOperand);
        assert(ifOp->getResult(i).getType() == vecOperand.getType());
      }

      return ifOp->getResult(cast<OpResult>(operand).getResultNumber());
      // ICT_ERROR("ConvertPolygeistToNPUPass::vectorizeOperand(): "
      //           "scf.if with multi-results not supported now!\n");
      // ifOp->print(llvm::errs());
      // llvm::errs() << "\n";
      // exit(-1);
    } else {
      ICT_ERROR("ConvertPolygeistToNPUPass::vectorizeOperand(): operand not "
              "found in valueVectorMap\n");
      definingOp->print(llvm::errs());
      llvm::errs() << "\n";
      exit(-1);
    }
  }
}


Operation *ConvertPolygeistToNPUPass::vectorGeneralOp(Operation *op) {
  ICT_DEBUG("ConvertPolygeistToNPU:vectorGeneralOp(): current operation:\n");
  op->dump();
  ICT_DEBUG("ConvertPolygeistToNPU:vectorGeneralOp(): current operation: end\n");
  if(!shouldVectorize(op)) {
    ICT_DEBUG("ConvertPolygeistToNPU:vectorGeneralOp(): op is in a "
              "reduction pattern, should not vectorize.\n");
    return op;
  }
  SmallVector<Type, 8> vectorTypes;
  for (Value result : op->getResults())
    vectorTypes.push_back(
        VectorType::get({vectorizeSize}, result.getType()));

  SmallVector<Value, 8> vectorOperands;
  for (Value operand : op->getOperands()) {
    Value vecOperand = vectorizeOperand(operand);
    vectorOperands.push_back(vecOperand);
  }

  // NOTE: The following comments are from the original code.
  // Create a clone of the op with the proper operands and return types.
  // TODO: The following assumes there is always an op with a fixed
  // name that works both in scalar mode and vector mode.
  // TODO: Is it worth considering an Operation.clone operation which
  // changes the type so we can promote an Operation with less boilerplate?
  OpBuilder builder(op);
  builder.setInsertionPoint(op);
  Operation *vecOp =
      builder.create(op->getLoc(), op->getName().getIdentifier(),
                           vectorOperands, vectorTypes, op->getAttrs());
  insertMap(op, vecOp);
  op->replaceAllUsesWith(vecOp);
  ICT_DEBUG("ConvertPolygeistToNPU:vectorGeneralOp(): new operation:\n");
  vecOp->dump();
  ICT_DEBUG("ConvertPolygeistToNPU:vectorGeneralOp(): new operation: end\n");
  return vecOp;
}

Operation *ConvertPolygeistToNPUPass::vectorFuncCallOp(func::CallOp funcCallOp) {
  llvm::StringRef funcName = funcCallOp.getCallee();
  // Now, here should have no func call. If there is, report error, check it.
  // (Most likely it's because of an CUDA math API call that hasn't been
  // processed yet.)
  ICT_ERROR("ConvertPolygeistToNPU:vectorFuncCallOp(): there is a func call! Check it: \n");
  funcCallOp.dump();
  exit(-1);
}

/// Check if the `op` should vectorize.
///    In reduction cases, such as reduce_max, need the max num of a vector,
///    so should not to vectorize, use scalar fmax instead.

// Check if the `op` is in a reduction pattern. Now, we think
// `op` in the following pattern is a reduction pattern:
//    scf.for() {
//      scf.parallel() {
//        funcCallOp
//      }
//    }
// Why? Because in the current softmax case, the reduction part's
// scf.parallel is interchanged inside the scf.for, through the polygeist's
// barrier elim passes.
bool ConvertPolygeistToNPUPass::shouldVectorize(Operation *op) {
  // get op's scf.parallel op.
  auto parentScfParallelOp = op->getParentOfType<scf::ParallelOp>();
  if (!parentScfParallelOp)
    return false;
  
  CHECK_NULLPTR(parentScfParallelOp);
  if(parentScfParallelOp->getAttr("reduction")) {
    // This scf.parallel has already been marked as a reduction pattern.
    return false;
  }
  // Check if parentScfParallelOp has a scf.for parent. If so, it is a
  // reduction pattern.
  auto parentScfForOp = parentScfParallelOp->getParentOfType<scf::ForOp>();
  if(parentScfForOp != nullptr) {
    ICT_DEBUG("ConvertPolygeistToNPU:shouldVectorize(): op is in a "
              "reduction pattern, should not vectorize.\n");
    // add a metadata to scf.parallel
    OpBuilder builder(op->getContext());
    parentScfParallelOp->setAttr("reduction", builder.getUnitAttr());
    return false;
  } else {
    return true;
  }
}

Operation *ConvertPolygeistToNPUPass::vectorizeOneOperation(Operation *op) {
  // assert(!isa<vector::TransferReadOp>(op) &&
  //       "vector.transfer_read cannot be further vectorized");
  // assert(!isa<vector::TransferWriteOp>(op) &&
  //       "vector.transfer_write cannot be further vectorized");
  if (isa<vector::TransferReadOp, vector::TransferWriteOp, vector::BroadcastOp>(op) ||
      isa<npu::VReduceF32Op>(op))
    return op;

  // Now, only process vectorization of memref.load, memref.store, addf.
  if (auto loadOp = llvm::dyn_cast<memref::LoadOp>(op)) 
    return vectorizeMemrefLoad(loadOp);
  if (auto storeOp = llvm::dyn_cast<memref::StoreOp>(op))
    return vectorizeMemrefStore(storeOp);
  if (auto loadOp = llvm::dyn_cast<LLVM::LoadOp>(op))
    return vectorizeLLVMLoad(loadOp);
  if (auto storeOp = llvm::dyn_cast<LLVM::StoreOp>(op))
    return vectorizeLLVMStore(storeOp);
  
  if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
          arith::MaxNumFOp, arith::MinNumFOp, arith::NegFOp, 
          arith::CmpFOp>(op))
    return vectorGeneralOp(op);
  
  if (auto selectOp = dyn_cast<arith::SelectOp>(op)) {
    if (selectOp.getType().isF32())
      return vectorGeneralOp(op);
    return nullptr;
  }
  
  if (isa<math::ExpOp, math::TanhOp, math::RsqrtOp, math::SqrtOp,
          math::LogOp, math::AbsFOp>(op))
    return vectorGeneralOp(op);

  if (auto funcCallOp = dyn_cast<func::CallOp>(op))
    return vectorFuncCallOp(funcCallOp);   // Now, should not reach here.
  return nullptr;
}

// Convert scf.parallel to scf.for.
void ConvertPolygeistToNPUPass::convertScfParallelToScfFor(
    gpu::GPUFuncOp gpuFunc) {
  gpuFunc.walk([&](scf::ParallelOp parallelOp) {
    // Note: now we can only process the case that the number of loops is 1.
    // i.e. there only be thread_id.x.
    if (parallelOp.getNumLoops() != 1) {
      ICT_ERROR("ConvertPolygeistToNPU:convertScfParallelToScfFor(): "
                "parallelOp.getNumLoops() != 1\n");
      exit(-1);
    }
    OpBuilder builder(parallelOp);
    builder.setInsertionPoint(parallelOp);
    auto loc = parallelOp.getLoc();
    auto lowerBounds = parallelOp.getLowerBound();
    auto upperBounds = parallelOp.getUpperBound();
    auto ivs = parallelOp.getInductionVars();
    // Note: scf.parallel can have nested loops, but scf.for can only have one
    // loop. And here, we can only process scf.parallel with 1 loop. Haven't
    // considered nested loops yet.
    if (lowerBounds.size() != 1 || upperBounds.size() != 1 || ivs.size() != 1) {
      ICT_ERROR("ConvertPolygeistToNPU:convertScfParallelToScfFor(): "
                "lowerBounds.size() != 1 || upperBounds.size() != 1 || "
                "steps.size() != 1\n");
      exit(-1);
    }
    Value lowerBound = lowerBounds[0];
    Value upperBound = upperBounds[0];
    Value step;
    // Check if the scf.parallel has `reduction` attribute.
    if(parallelOp->getAttr("reduction")) {
      // In a reduction pattern, step is 1.
      step = builder.create<arith::ConstantIndexOp>(loc, 1);
    } else {
      step = builder.create<arith::ConstantIndexOp>(loc, vectorizeSize);
    }
    auto iv = ivs[0];

    auto loop = builder.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    builder.setInsertionPointToStart(loop.getBody());
    auto &scfParallelOps = parallelOp.getBody()->getOperations();

    // Move the operations in the scf.parallel to the scf.for loop. Note: do not
    // need the last yield op, because scf.for has its yield op.
    loop.getBody()->getOperations().splice(
        loop.getBody()->begin(), scfParallelOps, scfParallelOps.begin(),
        --(scfParallelOps.end()));
    iv.replaceAllUsesWith(loop.getInductionVar());
    parallelOp.erase();
  });

  // replace gpu.block_dim ops.
  SmallVector<int> blockDim;

  if (failed(mlir::npu::getBlockSize(blockDim))) {
    ICT_ERROR("ConvertPolygeistToNPUPass::convertScfParallelToScfFor: "
              "POLYGEIST_GPU_KERNEL_BLOCK_SIZE is not set!\n");
    exit(-1);
  }

  std::vector<Operation *> toErase;
  gpuFunc.walk([&](gpu::BlockDimOp gpuBlockDimOp) {
    auto dimension = static_cast<int>(gpuBlockDimOp.getDimension());

    ICT_DEBUG("ConvertPolygeistToNPU:convertScfParallelToScfFor(): replace gpu.block_dim op with thread loop bound\n");
    OpBuilder builder(gpuFunc);
    builder.setInsertionPoint(gpuBlockDimOp);
    auto loc = gpuBlockDimOp.getLoc();
    Value blockDimIndex = builder.create<arith::ConstantIndexOp>(loc, blockDim[dimension]);
    gpuBlockDimOp.replaceAllUsesWith(blockDimIndex);
    toErase.push_back(gpuBlockDimOp);
  });

  // replace gpu.grid_dim with npu.block_num
  gpuFunc.walk([&](gpu::GridDimOp gpuGridDimOp) {
    auto dimension = gpu::stringifyDimension(gpuGridDimOp.getDimension()).upper();
    
    ICT_DEBUG("ConvertPolygeistToNPU:convertScfParallelToScfFor(): replace gpu.grid_dim with npu.block_num\n");
    
    OpBuilder builder(gpuFunc);
    builder.setInsertionPoint(gpuGridDimOp);
    auto loc = gpuGridDimOp.getLoc();
    auto gridDimOp = builder.create<npu::BlockNumOp>(loc, builder.getI64Type(), dimension);
    gpuGridDimOp.replaceAllUsesWith(gridDimOp->getResults()[0]);
    toErase.push_back(gpuGridDimOp);
  });

  for (Operation *op : llvm::reverse(toErase)) {
    op->erase();
  }
}

// Convert block dim to scf.for loop wrapper.
// WARNNING:: Here is hard coding now! onlu for the simple vecadd case.
void ConvertPolygeistToNPUPass::wrapvectoriedBlockWithScfFor(gpu::GPUFuncOp gpuFunc) {
  // Get kernel dim info: now mainly block dim.
  // Now, for vecadd example, just consider blockDimX.
  auto blockDimX = gpuFunc.getKnownBlockSize(gpu::Dimension::x);
  if(!blockDimX.has_value()) {
    ICT_ERROR("ConvertPolygeistToNPU:wrapvectoriedBlockWithScfFor(): blockDimX is not set!\n");
    exit(-1);
  }
  // Try to eliminate the limitation of blockDimX == 512 or 256.
  // if(blockDimX.value() != 512 && blockDimX.value() != 256) {
  //   ICT_DEBUG("ConvertPolygeistToNPU:wrapvectoriedBlockWithScfFor(): blockDimX is not 512, skip for now!\n");
  //   return;
  // }
  // create a scf.for op to wrap the second block.
  OpBuilder builder(gpuFunc);
  Block *entryBlock = &gpuFunc.getBody().front();

  auto terminator = entryBlock->getTerminator();
  CHECK_NULLPTR(terminator);

  // build scf.for op.
  builder.setInsertionPointToEnd(entryBlock);
  auto loc = entryBlock->front().getLoc();
  Value lowerBound = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value upperBound = builder.create<arith::ConstantIndexOp>(loc, blockDimX.value());
  Value step = builder.create<arith::ConstantIndexOp>(loc, vectorizeSize);
  auto forOp = builder.create<scf::ForOp>(loc, lowerBound, upperBound, step);
  builder.clone(*terminator);
  builder.setInsertionPointToStart(forOp.getBody());

  // Clone the operations in the entry block to the scf.for block.
  std::vector<Operation *> toErase;
  IRMapping mapping;
  for(Operation &op : entryBlock->getOperations()) {
    toErase.push_back(&op);
    if(terminator == &op) {
      break;
    }
    builder.clone(op, mapping);
  }
  // delete original operations.
  for(Operation *op : llvm::reverse(toErase)) {
    op->erase();
  }

  // Replace and delete gpu.thread_id x.
  forOp->walk([&](gpu::ThreadIdOp gpuThreadIdOp) {
    if(gpuThreadIdOp.getDimension() == gpu::Dimension::x) {
      Value newOffset = forOp.getInductionVar();
      gpuThreadIdOp.replaceAllUsesWith(newOffset);
      gpuThreadIdOp.erase();
    }
  });

  // delete other gpu.thread_id ops.
  gpuFunc.walk([&](gpu::ThreadIdOp gpuThreadIdOp) {
    ICT_DEBUG("ConvertPolygeistToNPU:wrapvectoriedBlockWithScfFor(): delete gpu.thread_id op\n");
    gpuThreadIdOp.dump();
    gpuThreadIdOp.erase();
  });

  // delete gpu.block_dim ops.
  gpuFunc.walk([&](gpu::BlockDimOp gpuBlockDimOp) {
    ICT_DEBUG("ConvertPolygeistToNPU:wrapvectoriedBlockWithScfFor(): delete gpu.block_dim op\n");
    gpuBlockDimOp.dump();
    gpuBlockDimOp.erase();
  });

  gpuFunc.walk([&](gpu::GridDimOp gpuGridDimOp) {
    ICT_DEBUG("ConvertPolygeistToNPU:wrapvectoriedBlockWithScfFor(): delete gpu.grid_dim op\n");
    gpuGridDimOp.dump();
    gpuGridDimOp.erase();
  });

  // block_id op should be keeped.
}

Type myConvertMemrefElementTypeForLLVMPointer(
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

namespace {
/// Base class for patterns lowering memory access operations.
template <typename OpTy>
struct CLoadStoreOpLowering : public ConvertOpToLLVMPattern<OpTy> {
protected:
  using ConvertOpToLLVMPattern<OpTy>::ConvertOpToLLVMPattern;

  /// Emits the IR that computes the address of the memory being accessed.
  Value getAddress(OpTy op,
                   typename ConvertOpToLLVMPattern<OpTy>::OpAdaptor adaptor,
                   ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    MemRefType originalType = op.getMemRefType();
    auto convertedType = dyn_cast_or_null<LLVM::LLVMPointerType>(
        this->getTypeConverter()->convertType(originalType));
    if (!convertedType) {
      (void)rewriter.notifyMatchFailure(loc, "unsupported memref type");
      return nullptr;
    }

    SmallVector<LLVM::GEPArg> args = llvm::to_vector(llvm::map_range(
        adaptor.getIndices(), [](Value v) { return LLVM::GEPArg(v); }));
    auto elTy = myConvertMemrefElementTypeForLLVMPointer(
        originalType, *this->getTypeConverter());
    if (!elTy) {
      (void)rewriter.notifyMatchFailure(loc, "unsupported memref type");
      return nullptr;
    }
    // Set memory space: 
    //    1 -> 1 (__gm__ -> __gm__)
    //    5 -> 6 (__shared__ -> UB)
    unsigned memorySpace = originalType.getMemorySpaceAsInt();
    if(memorySpace == 5) {
      memorySpace = 6;
    }
    return rewriter.create<LLVM::GEPOp>(
        loc,
        LLVM::LLVMPointerType::get(op.getContext(),
                                   memorySpace),
        elTy, adaptor.getMemref(), args);
  }
};

/// Pattern for lowering a memory load.
struct CLoadOpLowering : public CLoadStoreOpLowering<memref::LoadOp> {
public:
  using CLoadStoreOpLowering<memref::LoadOp>::CLoadStoreOpLowering;

  LogicalResult
  matchAndRewrite(memref::LoadOp loadOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value address = getAddress(loadOp, adaptor, rewriter);
    if (!address)
      return failure();

    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(
        loadOp,
        typeConverter->convertType(loadOp.getMemRefType().getElementType()),
        address);
    return success();
  }
};

/// Pattern for lowering a memory store.
struct CStoreOpLowering : public CLoadStoreOpLowering<memref::StoreOp> {
public:
  using CLoadStoreOpLowering<memref::StoreOp>::CLoadStoreOpLowering;

  LogicalResult
  matchAndRewrite(memref::StoreOp storeOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value address = getAddress(storeOp, adaptor, rewriter);
    if (!address)
      return failure();

    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(storeOp, adaptor.getValue(),
                                               address);
    return success();
  }
};

/// Try to match the kind of a memref.atomic_rmw to determine whether to use a
/// lowering to llvm.atomicrmw or fallback to llvm.cmpxchg.
static std::optional<LLVM::AtomicBinOp>
matchSimpleAtomicOp(memref::AtomicRMWOp atomicOp) {
  switch (atomicOp.getKind()) {
  case arith::AtomicRMWKind::addf:
    return LLVM::AtomicBinOp::fadd;
  case arith::AtomicRMWKind::addi:
    return LLVM::AtomicBinOp::add;
  case arith::AtomicRMWKind::assign:
    return LLVM::AtomicBinOp::xchg;
  case arith::AtomicRMWKind::maximumf:
    return LLVM::AtomicBinOp::fmax;
  case arith::AtomicRMWKind::maxs:
    return LLVM::AtomicBinOp::max;
  case arith::AtomicRMWKind::maxu:
    return LLVM::AtomicBinOp::umax;
  case arith::AtomicRMWKind::minimumf:
    return LLVM::AtomicBinOp::fmin;
  case arith::AtomicRMWKind::mins:
    return LLVM::AtomicBinOp::min;
  case arith::AtomicRMWKind::minu:
    return LLVM::AtomicBinOp::umin;
  case arith::AtomicRMWKind::ori:
    return LLVM::AtomicBinOp::_or;
  case arith::AtomicRMWKind::andi:
    return LLVM::AtomicBinOp::_and;
  default:
    return std::nullopt;
  }
  llvm_unreachable("Invalid AtomicRMWKind");
}

static StringRef demoteAtomicBinOp(LLVM::AtomicBinOp binOp) {
  switch (binOp) {
  case LLVM::AtomicBinOp::fadd:
    return "llvm.fadd";
  case LLVM::AtomicBinOp::add:
    return "llvm.add";
  case LLVM::AtomicBinOp::fmax:
    return "llvn.fmax";
  case LLVM::AtomicBinOp::max:
    return "llvn.max";
  case LLVM::AtomicBinOp::fmin:
    return "llvn.fmin";
  case LLVM::AtomicBinOp::min:
    return "llvn.min";
  default:
    llvm_unreachable("Invalid AtomicBinOp");
  }
}

struct CAtomicRMWOpLowering : public CLoadStoreOpLowering<memref::AtomicRMWOp> {
  using CLoadStoreOpLowering<memref::AtomicRMWOp>::CLoadStoreOpLowering;

  LogicalResult
  matchAndRewrite(memref::AtomicRMWOp atomicOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto maybeKind = matchSimpleAtomicOp(atomicOp);
    if (!maybeKind)
      return failure();
    auto dataPtr = getAddress(atomicOp, adaptor, rewriter);
    if (!dataPtr)
      return failure();

    if (auto ptrTy = dyn_cast<LLVM::LLVMPointerType>(dataPtr.getType())) {
      auto addrSpace = ptrTy.getAddressSpace();
      if (addrSpace == 6) {
        auto loc = atomicOp.getLoc();
        // Expand atomic op to load-op-store sequence.
        auto elemTy = typeConverter->convertType(atomicOp.getMemRefType().getElementType());
        auto loadOp = rewriter.create<LLVM::LoadOp>(
            loc, elemTy, dataPtr);
        auto opName = demoteAtomicBinOp(*maybeKind);
        auto op = rewriter.create(loc, rewriter.getStringAttr(opName), 
              ArrayRef<Value>{loadOp, adaptor.getValue()}, ArrayRef<Type>{elemTy});
        auto storeOp = rewriter.create<LLVM::StoreOp>(loc, op->getResult(0), dataPtr);
        rewriter.replaceOp(atomicOp, op);
        return success();
      }

      rewriter.replaceOpWithNewOp<LLVM::AtomicRMWOp>(
          atomicOp, *maybeKind, dataPtr, adaptor.getValue(),
          LLVM::AtomicOrdering::acq_rel);
      return success();
    }

    return failure();
  }
};


};

/// Appends the patterns lowering operations from the Memref dialect to the LLVM
/// dialect using the C-style type conversion, i.e. converting memrefs to
/// pointer to arrays of arrays.
static void
populateCStyleMemRefLoweringPatterns(RewritePatternSet &patterns,
                                     LLVMTypeConverter &typeConverter) {
  patterns.add<CLoadOpLowering, CStoreOpLowering,
               CAtomicRMWOpLowering>(typeConverter);
}

void populatePolygeistToLLVMConversionPatterns(LLVMTypeConverter &converter,
                                               RewritePatternSet &patterns);

void ConvertPolygeistToNPUPass::convertModule(ModuleOp m) {
  const auto &dataLayoutAnalysis = getAnalysis<DataLayoutAnalysis>();
  LowerToLLVMOptions options(&getContext(),
                               dataLayoutAnalysis.getAtOrAbove(m));
  options.useBarePtrCallConv = false;
  options.dataLayout = llvm::DataLayout("e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128");
  options.useOpaquePointers = false;

  LLVMTypeConverter converter(&getContext(), options, &dataLayoutAnalysis);
  converter.addConversion([&](MemRefType type) -> std::optional<Type> {
    auto elementType = myConvertMemrefElementTypeForLLVMPointer(type, converter);
    if(!elementType) {
      return Type();
    }

    // NPU func(Here represent as GPU func) ptr arguments' memory space is 1(i.e.__gm__)
    // return LLVM::LLVMPointerType::get(type.getContext(), elementType, 1);
    return LLVM::LLVMPointerType::get(type.getContext(), type.getMemorySpaceAsInt());
  });

  {
    // Lowering scf to cf dialect.
    RewritePatternSet patterns(&getContext());
    populateSCFToControlFlowConversionPatterns(patterns);

    LLVMConversionTarget target(getContext());
    target.addLegalDialect<::mlir::cf::ControlFlowDialect>();
    target.addLegalDialect<::mlir::gpu::GPUDialect>();
    target.addLegalDialect<::mlir::arith::ArithDialect>();

    target.addIllegalDialect<::mlir::scf::SCFDialect>();
    if (failed(applyPartialConversion(m, target, std::move(patterns)))) {
      ICT_ERROR("ConvertPolygeistToNPU:convertModule(): lowering scf to cf:: applyPartialConversion failed!\n");
      exit(-1);
    }
  }

  {
    // Lowering GPUFuncOp, ControlFlow dialect and arith dialect to LLVM dialect.
    RewritePatternSet patterns(&getContext());
    LLVMTypeConverter gpuFuncConverter(&getContext());
    gpuFuncConverter.addConversion([&](MemRefType type) -> std::optional<Type> {
      auto elementType = myConvertMemrefElementTypeForLLVMPointer(type, gpuFuncConverter);
      if(!elementType) {
        return Type();
      }

      // addrspace: 
      //    1 -> 1 (__gm__ -> __gm__)
      //    5 -> 6 (__shared__ -> UB)
      if(type.getMemorySpaceAsInt() == 5) {
        return LLVM::LLVMPointerType::get(type.getContext(), 6);
      }
      else {
        return LLVM::LLVMPointerType::get(type.getContext(), 1);
      }
    });

    LLVMTypeConverter partPolygeistConverter(&getContext());
    partPolygeistConverter.addConversion([&](MemRefType type) -> std::optional<Type> {
      auto elementType = myConvertMemrefElementTypeForLLVMPointer(type, gpuFuncConverter);
      if (!elementType) {
        return Type();
      }
      if(type.getMemorySpaceAsInt() == 0)
        return LLVM::LLVMPointerType::get(type.getContext(), 6);
      if(type.getMemorySpaceAsInt() == 5)
        return LLVM::LLVMPointerType::get(type.getContext(), 6);
      else if(type.getMemorySpaceAsInt() == 6)
        return LLVM::LLVMPointerType::get(type.getContext(), 6);
      else {
        ICT_ERROR("ConvertPolygeistToNPU:runOnOperation(): "
                  "type.getMemorySpaceAsInt() != 0, 5 or 6\n");
        ICT_ERROR("type.getMemorySpaceAsInt(): " << type.getMemorySpaceAsInt() << "\n");
        exit(-1);
      }
    });

    populateCStyleMemRefLoweringPatterns(patterns, gpuFuncConverter);
    populatePartPolygeistToLLVMPatterns(patterns, partPolygeistConverter);
    populateGPUFuncToLLVMPatterns(patterns, gpuFuncConverter, "cuda");
    cf::populateControlFlowToLLVMConversionPatterns(gpuFuncConverter, patterns);
    arith::populateArithToLLVMConversionPatterns(gpuFuncConverter, patterns);
    
    LLVMConversionTarget target(getContext());
    target.addLegalDialect<::mlir::LLVM::LLVMDialect>();
    target.addLegalDialect<::mlir::gpu::GPUDialect>();
    
    target.addIllegalDialect<::mlir::cf::ControlFlowDialect>();
    target.addIllegalDialect<::mlir::arith::ArithDialect>();
    target.addIllegalOp<gpu::GPUFuncOp>();
    if (failed(applyPartialConversion(m, target, std::move(patterns)))) {
      ICT_ERROR("ConvertPolygeistToNPU:convertModule(): lowering to llvm:: applyPartialConversion failed!\n");
      exit(-1);
    }
  }

  {
    // Lowering other ops of GPU dialect to NVVM dialect.
    RewritePatternSet patterns(&getContext());

    populateGpuToNVVMConversionPatterns(converter, patterns);
    
    LLVMConversionTarget target(getContext());
    target.addLegalDialect<::mlir::NVVM::NVVMDialect>();
    
    target.addIllegalDialect<gpu::GPUDialect>();
    target.addLegalOp<gpu::YieldOp, gpu::GPUModuleOp, gpu::ModuleEndOp>();
    if (failed(applyPartialConversion(m, target, std::move(patterns)))) {
      ICT_ERROR("ConvertPolygeistToNPU:convertModule(): lowering gpu to nvvm:: "
                "applyPartialConversion failed!\n");
      exit(-1);
    }
  }
}

// This function first put the gpu module's region to a new temp MLIR module,
// then proecss the new MLIR module, ensure that convertModule() process the 
// `clean` new MLIR module.

// Now: it is the same as the ConvertPolygeistToLLVM pass.
void ConvertPolygeistToNPUPass::convertToLLVM() {
  ModuleOp m = getOperation();
  std::vector<mlir::gpu::GPUModuleOp> gpuModules;
  m->walk([&](mlir::gpu::GPUModuleOp gpum) { gpuModules.push_back(gpum); });


  for(auto gpuModule : gpuModules) {
    // For now, skip other vecadd kernels, only process vecadd kernel with blockDimX = 512.
    // auto gpuFunc = llvm::dyn_cast_or_null<gpu::GPUFuncOp>(gpuModule.getBodyRegion().front().front());
    // CHECK_NULLPTR(gpuFunc);
    // auto blockDimX = gpuFunc.getKnownBlockSize(gpu::Dimension::x);
    // if(!blockDimX.has_value()) {
    //   ICT_ERROR("ConvertPolygeistToNPU:convertToLLVM(): blockDimX is not set!\n");
    //   exit(-1);
    // }
    // if(blockDimX.value() != 512 && blockDimX.value() != 256) {
    //   ICT_DEBUG("ConvertPolygeistToNPU:convertToLLVM(): blockDimX is not 512, skip for now!\n");
    //   continue;
    // }

    mlir::ModuleOp tmpModule(
        mlir::ModuleOp::create(mlir::OpBuilder(m->getContext()).getUnknownLoc()));

    Block *block = &tmpModule->getRegion(0).front();
    gpuModule->moveBefore(block, block->end());
    convertModule(tmpModule);
    block = &m->getRegion(0).front();
    gpuModule->moveBefore(block, block->end());
    tmpModule.erase();
  }
}

static LogicalResult processBlockReduceOps(Operation *op) {
  SmallVector<Operation*> blockReduceOps;

  op->walk([&](Operation *innerOp) {
    if (isa<polygeist::BlockReduceSumOp, polygeist::BlockReduceMaxOp>(innerOp)) {
      blockReduceOps.push_back(innerOp);
    }
  });

  for (auto reduceOp : blockReduceOps) {
    if (!reduceOp->hasOneUse())
      return failure();
    
    auto users = llvm::to_vector<>(reduceOp->getUsers());
    auto storeOp = dyn_cast<memref::StoreOp>(users[0]);
    if (!storeOp) return failure();

    auto parOp = dyn_cast<scf::ParallelOp>(reduceOp->getParentOp());
    if (!parOp || parOp != storeOp->getParentOp() ||
        storeOp->getNextNode() != parOp.getRegion().front().getTerminator())
      return failure();
    
    auto loc = reduceOp->getLoc();
    auto input = reduceOp->getOperand(0);
    auto dstAddr = storeOp.getMemref();
    
    auto memrefType = cast<MemRefType>(dstAddr.getType());
    assert(memrefType.getRank() == 1 && memrefType.hasStaticShape());

    auto shape = memrefType.getShape();
    auto elemTy = memrefType.getElementType();
    auto elemNum = memrefType.getNumElements();

    // Temp buffer must be allocated on shared memory.
    auto affineMap = AffineMap::getMultiDimIdentityMap(1, op->getContext());

    auto newMemrefTy = MemRefType::get(
          shape, elemTy, affineMap, /*addrSpace=*/5);

    // Alloca another temp storage to hold the input data.
    OpBuilder builder(parOp);
    
    Value tempAddr;
    bool eraseParalellOp = false;
     
    if (auto loadOp = input.getDefiningOp<memref::LoadOp>()) {
      tempAddr = loadOp.getMemref();
      eraseParalellOp = true;
    } else {
      tempAddr = builder.create<memref::AllocaOp>(loc, newMemrefTy);
    }
    
    // Insert a new storeOp to store input of reduction into temp addr.
    builder.setInsertionPoint(storeOp);
    builder.create<memref::StoreOp>(loc,
        input, tempAddr, storeOp.getIndices());

    // Create a vectorized reduction op after orignal parallel loop.
    builder.setInsertionPointAfter(parOp);
    
    SmallVector<Value, 1> indices;
    indices.push_back(builder.create<arith::ConstantOp>(loc, builder.getIndexAttr(0)));

    auto vecType = VectorType::get(shape, elemTy);
    auto memToVec = builder.create<vector::TransferReadOp>(
          loc, vecType, tempAddr, indices, affineMap);
    
    auto reduced = builder.create<npu::VReduceF32Op>(
          loc, elemTy, memToVec, elemNum, 
          isa<polygeist::BlockReduceSumOp>(reduceOp) ? "sum" : "max");
    
    auto broadcasted = builder.create<vector::BroadcastOp>(
          loc, vecType, reduced);
    
    builder.create<vector::TransferWriteOp>(loc, broadcasted, dstAddr, indices, affineMap);

    // Remove reduce and store
    storeOp->erase();
    reduceOp->erase();
    
    // Remove the parallelOp if neccessary
    if (eraseParalellOp)
      parOp->erase();
  }
  
  return success();
}

void ConvertPolygeistToNPUPass::runOnOperation() {
  ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): Before execute:\n");
  getOperation()->dump();
  ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): Before execute: end\n");

  /// Processing the `polygeist.block_reduce_*` opearations.
  if (failed(processBlockReduceOps(getOperation())))
    return signalPassFailure();
  
  ICT_DEBUG("After processBlockReduceOps(): \n");
  getOperation()->dump();
  ICT_DEBUG("end dump\n");

  /// Vectorize.
  // TODO:: 可以先跳过包含scf.if 的func，这样简化一些
  getOperation()->walk([&](gpu::GPUFuncOp gpuFunc) {
    if (vectorizeSize > 1) {
      std::vector<Operation *> toVectorizedOps;
      gpuFunc.walk<WalkOrder::PreOrder>([&](Operation *op) {
        toVectorizedOps.push_back(op);
      });
      for(Operation *op : toVectorizedOps) {
        vectorizeOneOperation(op);
      }
      for(Operation *op : toEraseOps) {
        op->erase();
      }
      toEraseOps.clear();
    }

    // Now no inline and outline, so no need to convert scf.parallel to scf.for.
    // // Convert block dim to scf.for loop wrapper
    // wrapvectoriedBlockWithScfFor(gpuFunc);

    convertScfParallelToScfFor(gpuFunc);
  });

  ICT_DEBUG("Before processing scf.if with vectorized condition: \n");
  getOperation()->dump();
  ICT_DEBUG("end dump\n");

  SmallVector<Operation*> toEraseOps;
  /// Processing the scf.if with vectorized condition expr.
  getOperation()->walk([&](scf::IfOp ifOp) {
    auto condition = ifOp->getOperand(0);
    if (condition.getType().isInteger(1))
      return;
    
    auto vecType = dyn_cast<VectorType>(condition.getType());
    assert(vecType && vecType.getElementType().isInteger(1));
    
    auto numResults = ifOp.getNumResults();
    assert(numResults <= 1);

    auto& thenBranch = ifOp.getThenRegion().front();
    auto& elseBranch = ifOp.getElseRegion().front();

    auto loc = ifOp.getLoc();
    OpBuilder builder(ifOp);
    
    if (numResults == 1 && isa<VectorType>(ifOp.getResultTypes().front())) {
      auto thenYieldVal = thenBranch.getTerminator()->getOperand(0);
      auto elseYieldVal = elseBranch.getTerminator()->getOperand(0);

      IRMapping mapper;
      
      // Clone all ops except the yieldOp in then block
      for (auto &op : thenBranch.without_terminator()) {
        builder.clone(op, mapper);
      }

      // Clone all ops except the yieldOp in else block
      for (auto &op : elseBranch.without_terminator()) {
        builder.clone(op, mapper);
      }

      auto selectOp = builder.create<arith::SelectOp>(
          loc, condition,
          mapper.lookupOrDefault(thenYieldVal),
          mapper.lookupOrDefault(elseYieldVal));
      
      ifOp->replaceAllUsesWith(selectOp);
      toEraseOps.push_back(ifOp);
      return;
    }

    if (numResults == 0) {
      auto thenWrite = dyn_cast_or_null<vector::TransferWriteOp>(thenBranch.getTerminator()->getPrevNode());
      auto elseWrite = dyn_cast_or_null<vector::TransferWriteOp>(elseBranch.getTerminator()->getPrevNode());

      if (thenWrite && elseWrite &&
          thenWrite.getSource() == elseWrite.getSource() &&
          thenWrite.getIndices() == elseWrite.getIndices()) {
        
        IRMapping mapper;
        for (auto &op : thenBranch.without_terminator()) {
          if (&op != thenWrite) {
            builder.clone(op, mapper);
          }
        }
        for (auto &op : elseBranch.without_terminator()) {
          if (&op != elseWrite) {
            builder.clone(op, mapper);
          }
        }

        auto selectOp = builder.create<arith::SelectOp>(
            loc, condition,
            mapper.lookupOrDefault(thenWrite.getValue()),
            mapper.lookupOrDefault(elseWrite.getValue()));

        auto newWrite = builder.create<vector::TransferWriteOp>(
            ifOp.getLoc(), selectOp, thenWrite.getSource(), thenWrite.getIndices(),
            thenWrite.getPermutationMapAttr(), thenWrite.getInBoundsAttr());
        
        ifOp.replaceAllUsesWith(newWrite);
        toEraseOps.push_back(ifOp);
        return;
      }
    }
    
    ICT_ERROR("ConvertPolygeistToNPUPass::runOnOperation(): Unspported case for scf.if:\n");
    ifOp->print(llvm::errs());
    exit(-1);
  });

  for (auto op : toEraseOps) {
    op->erase();
  }

  ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): After vectorize:\n");
  getOperation()->dump();
  ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): After vectorize: end\n");

  // Replace memref.alloca with addrspace 0(default) with addrspace 6(UB).
  // the memref.allocas with addrspace 0 are used to store the variables that
  // life time across the __syncthreads(), these variables are stored in the
  // default memory space by memref.alloca, but in the NPU, we need to store
  // them in the shared memory space(i.e. 5). Then the shared memory space will
  // be convert to UB space(i.e. 6), in the later procecssing.
  {
    getOperation()->walk([&](gpu::GPUFuncOp gpuFunc) {
      std::vector<memref::AllocaOp> waitProcessedMemrefAllocaOps;
      gpuFunc.walk([&](memref::AllocaOp allocaOp) {
        if(allocaOp.getType().getMemorySpaceAsInt() == 0) {
          waitProcessedMemrefAllocaOps.push_back(allocaOp);
        }
      });
      for(memref::AllocaOp allocaOp : waitProcessedMemrefAllocaOps) {
        OpBuilder builder(allocaOp);
        auto loc = allocaOp.getLoc();
        auto memrefType = allocaOp.getType();
        auto newMemrefType = MemRefType::get(
            memrefType.getShape(), memrefType.getElementType(),
            memrefType.getLayout(),
            mlir::IntegerAttr::get(builder.getIntegerType(64), 5));
        
        auto newAllocaOp = builder.create<memref::AllocaOp>(loc, newMemrefType, allocaOp.getOperands());
        auto castOp = builder.create<UnrealizedConversionCastOp>(loc, allocaOp.getType(), newAllocaOp.getMemref());
        
        // FIXME(wcao): If this alloca is used by load/store op, we should directly replace
        // the use by new alloca one with address space 5. Otherwise, we must keep the type
        // to avoid verifier errors.
        while (!allocaOp->use_empty()) {
          auto use = allocaOp->use_begin();
          auto owner = use->getOwner();
          if (isa<vector::TransferReadOp, vector::TransferWriteOp>(owner) ||
              isa<memref::LoadOp, memref::StoreOp>(owner)) {
            use->set(newAllocaOp.getMemref());
          } else {
            use->set(castOp->getResult(0));
          }
        }

        allocaOp.erase();
      }
      waitProcessedMemrefAllocaOps.clear();
    });
  }

  {
    getOperation()->walk([&](gpu::GPUFuncOp gpuFunc) {
      // Convert vector operations to NPU operations.
      RewritePatternSet patterns(&getContext());
      LLVMTypeConverter TransferConverter(&getContext());

      TransferConverter.addConversion(
        [](VectorType vecType) -> std::optional<Type> {
        if (vecType.getElementType().isInteger(1))
          return VectorType::get(vecType.getShape(),
              FloatType::getF32(vecType.getContext()));
        return vecType;
      });

      TransferConverter.addConversion(
          [&](MemRefType type) -> std::optional<Type> {
            auto elementType = myConvertMemrefElementTypeForLLVMPointer(
                type, TransferConverter);
            if (!elementType) {
              return Type();
            }
            if(type.getMemorySpaceAsInt() == 0)
              return LLVM::LLVMPointerType::get(type.getContext());
            if(type.getMemorySpaceAsInt() == 5)
              return LLVM::LLVMPointerType::get(type.getContext(), 6);
            else if(type.getMemorySpaceAsInt() == 6)
              return LLVM::LLVMPointerType::get(type.getContext(), 6);
            else {
              ICT_ERROR("ConvertPolygeistToNPU:runOnOperation(): "
                        "type.getMemorySpaceAsInt() != 0, 5 or 6\n");
              ICT_ERROR("type.getMemorySpaceAsInt(): " << type.getMemorySpaceAsInt() << "\n");
              exit(-1);
            }

            // return LLVM::LLVMPointerType::get(type.getContext(), 1);
          });
      // TransferConverter.addConversion(
      //     [&](IndexType type) { return IntegerType::get(type.getContext(), 64); });

      populateVectorToNPUPatterns(patterns, getContext(), TransferConverter);
      populateLowerToEmitCPatterns(patterns, getContext(), TransferConverter);
      populatePolygeistToLLVMConversionPatterns(TransferConverter, patterns);

      LLVMConversionTarget target(getContext());
      target.addLegalDialect<::mlir::gpu::GPUDialect>();
      target.addLegalDialect<::mlir::npu::NPUDialect>();
      target.addLegalDialect<::mlir::LLVM::LLVMDialect>();
      target.addLegalDialect<::mlir::emitc::EmitCDialect>();

      target.addDynamicallyLegalDialect<mlir::arith::ArithDialect>([](auto op) {
        if (isa<arith::ConstantOp>(op))
          return true;
  
        for (auto type : op->getOperandTypes()) {
          if (isa<VectorType>(type))
            return false;
        }
        return true;
      });

      target.addIllegalDialect<mlir::vector::VectorDialect>();
      target.addIllegalOp<mlir::gpu::BlockIdOp, mlir::gpu::ThreadIdOp>();
      target.addIllegalOp<mlir::memref::AllocaOp>();
      target.addIllegalOp<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                          arith::SIToFPOp, arith::UIToFPOp,
                          arith::FPToSIOp, arith::FPToUIOp>();
      target.addDynamicallyLegalOp<arith::IndexCastOp>([](arith::IndexCastOp castOp) {
        return (isa<IndexType>(castOp.getType()) || isa<IndexType>(castOp.getIn().getType()));
      });

      target.addIllegalDialect<mlir::polygeist::PolygeistDialect>();

      // FIXME(wcao): It's better to put arith/math to emitc conversion to the last stage
      // before mlu code generation.
      target.addIllegalOp<arith::AddFOp, arith::SubFOp, 
                          arith::MulFOp, arith::DivFOp, arith::RemFOp,
                          arith::NegFOp>();
      target.addIllegalDialect<mlir::math::MathDialect>();

      if (failed(
              applyPartialConversion(gpuFunc, target, std::move(patterns)))) {
        ICT_ERROR(
            "ConvertPolygeistToNPU:runOnOperation(): convert vector to npu "
            "applyPartialConversion failed!\n");
        exit(-1);
        return;
      }
    });
  }

  // getOperation()->walk([](UnrealizedConversionCastOp castOp) {
  //   if (castOp->getNumResults() == 1) {
  //     auto srcType = castOp.getInputs().front().getType();
  //     auto dstType = castOp.getOutputs().front().getType();
  //     if (isa<IndexType>(srcType) || isa<IndexType>(dstType)) {
  //       OpBuilder builder(castOp);
  //       auto newCast = builder.create<arith::IndexCastOp>(
  //         castOp.getLoc(), dstType, castOp.getInputs().front());
  //       castOp->replaceAllUsesWith(newCast->getResults());
  //     }
  //   }
  // });

  ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): After convert to NPU:\n");
  getOperation()->dump();
  ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): After convert to NPU: end\n");
  
  // // Convert Dialects to LLVM dialect and Intrinsic dialects.
  // convertToLLVM();

  // ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): After convert to LLVM:\n");
  // getOperation()->dump();
  // ICT_DEBUG("ConvertPolygeistToNPUPass::runOnOperation(): After convert to LLVM: end\n");
  
}

std::unique_ptr<Pass> mlir::polygeist::createConvertPolygeistToNPUPass(unsigned vectorizeSize) {
  return std::make_unique<ConvertPolygeistToNPUPass>(vectorizeSize);
}
