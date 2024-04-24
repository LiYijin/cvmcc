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

#include "NPU/NPUDialect.h"
#include "polygeist/Passes/VectorToNPU.h"
#include "polygeist/Passes/GPUNPULowering.h"
#include "NPU/MyDebug.h"

using namespace mlir;
using namespace polygeist;
using namespace vector;

#define VECTOR_SIZE 8

namespace {
struct ConvertPolygeistToNPUPass
    : public ConvertPolygeistToNPUBase<ConvertPolygeistToNPUPass> {
  DenseMap<Value, Value> valueVectorMap;
  DenseMap<Operation *, Operation *> opVectorMap;
  std::vector<Operation *> vectorizedOps;
  std::vector<Operation *> toEraseOps;
  void runOnOperation() override;
  void printOpNesting(Operation *op);
  void printOperation(Operation *op, int indent);
  void printRegion(Region &region, int indent);
  void printBlock(Block &block, int indent);
  void printIndent(int indent);
  Operation *vectorizeMemrefLoad(memref::LoadOp loadOp);
  Operation *vectorizeMemrefStore(memref::StoreOp storeOp);
  Operation *vectorGeneralOp(Operation *op);
  Operation *vectorizeOneOperation(Operation *op);
  Value vectorizeOperand(Value operand);
  void insertMap(Operation *op, Operation *newOp);
  void wrapvectoriedBlockWithScfFor(gpu::GPUFuncOp gpuFunc);
  void convertToLLVM();
  void convertModule(ModuleOp m);
};
} // namespace

// struct ParallelToNPULaunch :

void ConvertPolygeistToNPUPass::printOperation(Operation *op, int indent) {
  // Print the operation itself and some of its properties
  printIndent(indent);
  llvm::errs() << "visiting op: '" << op->getName() << "' with "
                << op->getNumOperands() << " operands and "
                << op->getNumResults() << " results\n";
  // Print the operation attributes
  if (!op->getAttrs().empty()) {
    printIndent(indent);
    llvm::errs() << op->getAttrs().size() << " attributes:\n";
    for (NamedAttribute attr : op->getAttrs()) {
      printIndent(indent);
      llvm::errs() << " - '" << attr.getName() << "' : '" << attr.getValue()
                    << "'\n";
    }
  }

  // Print the operation operands
  if (op->getNumOperands() > 0) {
    printIndent(indent);
    llvm::errs() << op->getNumOperands() << " operands:\n";
    for (Value operand : op->getOperands()) {
      printIndent(indent);
      llvm::errs() << " - " << operand << "\n";
    }
  }

  // Print the operation results
  if (op->getNumResults() > 0) {
    printIndent(indent);
    llvm::errs() << op->getNumResults() << " results:\n";
    for (Value result : op->getResults()) {
      printIndent(indent);
      llvm::errs() << " - " << result << "\n";
    }
  }

  // Recurse into each of the regions attached to the operation.
  printIndent(indent);
  llvm::errs() << " " << op->getNumRegions() << " nested regions:\n";
  indent++;
  for (Region &region : op->getRegions())
    printRegion(region, indent);
};

void ConvertPolygeistToNPUPass::printRegion(Region &region, int indent) {
  // A region does not hold anything by itself other than a list of blocks.
  printIndent(indent);
  llvm::errs() << "Region with " << region.getBlocks().size()
                << " blocks:\n";
  indent++;
  for (Block &block : region.getBlocks())
    printBlock(block, indent);
};

void ConvertPolygeistToNPUPass::printBlock(Block &block, int indent) {
  // Print the block intrinsics properties (basically: argument list)
  printIndent(indent);
  llvm::errs()
      << "Block with " << block.getNumArguments() << " arguments, "
      << block.getNumSuccessors()
      << " successors, and "
      // Note, this `.size()` is traversing a linked-list and is O(n).
      << block.getOperations().size() << " operations\n";

  // Block main role is to hold a list of Operations: let's recurse.
  indent++;
  for (Operation &op : block.getOperations())
    printOperation(&op, indent);
};

void ConvertPolygeistToNPUPass::printIndent(int indent) {
  for (int i = 0; i < indent; i++)
    llvm::errs() << "  ";
};

void ConvertPolygeistToNPUPass::printOpNesting(Operation *op) {
  printOperation(getOperation(), 0);
}

void ConvertPolygeistToNPUPass::insertMap(Operation *op, Operation *newOp) {
  vectorizedOps.push_back(newOp);
  opVectorMap[op] = newOp;
  toEraseOps.push_back(op);
  for (auto resultTuple :
       llvm::zip(op->getResults(), newOp->getResults())) {
    auto oldResult = std::get<0>(resultTuple);
    auto newResult = std::get<1>(resultTuple);
    valueVectorMap[oldResult] = newResult;
  }
}

Operation *ConvertPolygeistToNPUPass::vectorizeMemrefLoad(memref::LoadOp loadOp) {
  loadOp.dump();
  OpBuilder builder(loadOp);
  builder.setInsertionPoint(loadOp);
  MemRefType memrefType = loadOp.getMemRefType();
  Type elementType = memrefType.getElementType();
  // Check if the memref type is already a vector type, if not, convert it.
  if (!elementType.isa<VectorType>()) {
    // Assuming single element vectorization for simplicity.
    auto vectorType = VectorType::get({VECTOR_SIZE}, elementType);
    auto permutationMap = AffineMap::getMultiDimIdentityMap(
        loadOp.getIndices().size(), builder.getContext());
    auto newLoadOp = builder.create<vector::TransferReadOp>(
        loadOp.getLoc(), vectorType, loadOp.getMemRef(),
        loadOp.getIndices(), permutationMap);
    
    insertMap(loadOp, newLoadOp);
    loadOp.replaceAllUsesWith(newLoadOp.getResult());
    newLoadOp.dump();
    return newLoadOp;
  }
  ICT_ERROR("ConvertPolygeistToNPU: memref.load: memref type is already a "
            "vector type! Should not reach here!\n");
  exit(-1);
}

Operation *ConvertPolygeistToNPUPass::vectorizeMemrefStore(memref::StoreOp storeOp) {
  storeOp.dump();
  Value vectorValueToStore = vectorizeOperand(storeOp.getValueToStore());
  OpBuilder builder(storeOp);
  builder.setInsertionPoint(storeOp);
  MemRefType memrefType = storeOp.getMemRefType();
  Type elementType = memrefType.getElementType();
  // Check if the memref type is already a vector type, if not, convert it.
  if (!elementType.isa<VectorType>()) {
    // Assuming single element vectorization for simplicity.
    // auto vectorType = VectorType::get({VECTOR_SIZE}, elementType);
    auto permutationMap = AffineMap::getMultiDimIdentityMap(
        storeOp.getIndices().size(), builder.getContext());
    auto newStoreOp = builder.create<vector::TransferWriteOp>(
        storeOp.getLoc(), vectorValueToStore, storeOp.getMemRef(),
        storeOp.getIndices(), permutationMap);
    insertMap(storeOp, newStoreOp);
    newStoreOp.dump();
    return newStoreOp;
  }
  ICT_ERROR("ConvertPolygeistToNPU: memref.store: memref type is already a "
            "vector type! Should not reach here!\n");
  exit(-1);
}


Value ConvertPolygeistToNPUPass::vectorizeOperand(Value operand) {
  if(operand.getType().isa<VectorType>()) {
    return operand;
  }
  if(valueVectorMap.count(operand)) {
    return valueVectorMap[operand];
  } else {
    ICT_ERROR("ConvertPolygeistToNPUPass::vectorizeOperand(): operand not "
              "found in valueVectorMap\n");
    exit(-1);
  }
}


Operation *ConvertPolygeistToNPUPass::vectorGeneralOp(Operation *op) {
  op->dump();
  SmallVector<Type, 8> vectorTypes;
  for (Value result : op->getResults())
    vectorTypes.push_back(
        VectorType::get({VECTOR_SIZE}, result.getType()));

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
  return vecOp;
}

Operation *ConvertPolygeistToNPUPass::vectorizeOneOperation(Operation *op) {
  assert(!isa<vector::TransferReadOp>(op) &&
        "vector.transfer_read cannot be further vectorized");
  assert(!isa<vector::TransferWriteOp>(op) &&
        "vector.transfer_write cannot be further vectorized");

  op->dump();
  // Now, only process vectorization of memref.load, memref.store, addf.
  if (auto loadOp = llvm::dyn_cast<memref::LoadOp>(op)) 
    return vectorizeMemrefLoad(loadOp);
  if (auto storeOp = llvm::dyn_cast<memref::StoreOp>(op))
    return vectorizeMemrefStore(storeOp);
  if (auto addOp = dyn_cast<arith::AddFOp>(op))
    return vectorGeneralOp(addOp);
  return nullptr;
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
  if(blockDimX.value() != 512) {
    ICT_DEBUG("ConvertPolygeistToNPU:wrapvectoriedBlockWithScfFor(): blockDimX is not 512, skip for now!\n");
    return;
  }
  // create a scf.for op to wrap the second block.
  OpBuilder builder(gpuFunc);
  Block *entryBlock = &gpuFunc.getBody().front();
  // if(entryBlock->getNumSuccessors() != 1) {
  //   ICT_ERROR("ConvertPolygeistToNPU:wrapvectoriedBlockWithScfFor(): entry block has more than one successor!\n");
  //   exit(-1);
  // }

  std::vector<Operation *> movedOps;
  for(auto &op : entryBlock->getOperations()) {
    if(auto retOp = dyn_cast<gpu::ReturnOp>(op)) {
      // skip return op
      continue;
    }
    movedOps.push_back(&op);
  }

  builder.setInsertionPointToStart(entryBlock);
  auto loc = entryBlock->front().getLoc();
  Value lowerBound = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value upperBound = builder.create<arith::ConstantIndexOp>(loc, blockDimX.value());
  Value step = builder.create<arith::ConstantIndexOp>(loc, VECTOR_SIZE);
  auto forOp = builder.create<scf::ForOp>(loc, lowerBound, upperBound, step);
  
  Block *forBlock = forOp.getBody();
  builder.setInsertionPointToStart(forBlock);
  // Move instruction to the new block.
  
  Operation *terminalOp = forBlock->getTerminator();
  CHECK_NULLPTR(terminalOp);
  for(auto &op : movedOps) {
    op->moveBefore(terminalOp);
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

  gpuFunc.walk([&](gpu::BlockIdOp gpuBlockIdOp) {
    ICT_DEBUG("ConvertPolygeistToNPU:wrapvectoriedBlockWithScfFor(): delete gpu.block_id op\n");
    gpuBlockIdOp.dump();
    gpuBlockIdOp.erase();
  });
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

      // NPU func(Here represent as GPU func) ptr arguments' memory space is 1(i.e.__gm__)
      // return LLVM::LLVMPointerType::get(type.getContext(), elementType, 1);
      // Function arguments' memory space is 1(i.e.__gm__)
      return LLVM::LLVMPointerType::get(type.getContext(), 1);
    });
    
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
    auto gpuFunc = llvm::dyn_cast_or_null<gpu::GPUFuncOp>(gpuModule.getBodyRegion().front().front());
    CHECK_NULLPTR(gpuFunc);
    auto blockDimX = gpuFunc.getKnownBlockSize(gpu::Dimension::x);
    if(!blockDimX.has_value()) {
      ICT_ERROR("ConvertPolygeistToNPU:convertToLLVM(): blockDimX is not set!\n");
      exit(-1);
    }
    if(blockDimX.value() != 512) {
      ICT_DEBUG("ConvertPolygeistToNPU:convertToLLVM(): blockDimX is not 512, skip for now!\n");
      continue;
    }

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

void ConvertPolygeistToNPUPass::runOnOperation() {
  /// Vectorize.
  // TODO:: 可以先跳过包含scf.if 的func，这样简化一些
  getOperation()->walk([&](gpu::GPUFuncOp gpuFunc) {
    gpuFunc.walk<WalkOrder::PreOrder>([&](Operation *op) {
      vectorizeOneOperation(op);
    });
  });

  // Convert block dim to scf.for loop wrapper
  getOperation()->walk([&](gpu::GPUFuncOp gpuFunc) {
    wrapvectoriedBlockWithScfFor(gpuFunc);
  });

  // Erase old scalar operations.
  for (auto &op : toEraseOps) {
    op->erase();
  }

  {
    // Convert vector operations to NPU operations.
    RewritePatternSet patterns(&getContext());
    LLVMTypeConverter TransferConverter(&getContext());
    TransferConverter.addConversion([&](MemRefType type) -> std::optional<Type> {
      auto elementType = myConvertMemrefElementTypeForLLVMPointer(type, TransferConverter);
      if(!elementType) {
        return Type();
      }
      return LLVM::LLVMPointerType::get(type.getContext(), 1);
    });

    populateVectorToNPUPatterns(patterns, getContext(), TransferConverter);
    LLVMConversionTarget target(getContext());
    target.addLegalDialect<::mlir::gpu::GPUDialect>();
    // target.addLegalDialect<::mlir::arith::ArithDialect>();
    target.addLegalDialect<::mlir::npu::NPUDialect>();
    
    target.addIllegalDialect<mlir::vector::VectorDialect>();

    if(failed(applyPartialConversion(getOperation(), target, std::move(patterns)))) {
      ICT_ERROR("ConvertPolygeistToNPU:runOnOperation(): convert vector to npu "
                "applyPartialConversion failed!\n");
      exit(-1);
      return;
    }
  }
  
  // Convert Dialects to LLVM dialect and Intrinsic dialects.
  convertToLLVM();
}

std::unique_ptr<Pass> mlir::polygeist::createConvertPolygeistToNPUPass() {
  return std::make_unique<ConvertPolygeistToNPUPass>();
}