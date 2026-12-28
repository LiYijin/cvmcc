//===- PreInliner.cpp - Pre/Post Inliner Transformations -----------------------===//
//
// This file implements transformations among running mlir inliner pass.
//
//===----------------------------------------------------------------------===//

#include "NPU/Passes/Passes.h"
#include "polygeist/Dialect.h"
#include "polygeist/Ops.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include <memory>

using namespace mlir;

namespace {

/// Transformation before running mlir inliner pass.
/// Since the NVVM Dialect dose not implement the `DialectInlinerInterface`,
/// the callee device cuda function which contains `NVVM::Barrier0Op` cannot be
/// inlined. So before run inliner pass, we force convert `NVVM::Barrier0Op`
/// to `polygeist::BarrierOp` manually, to make inliner works.  
struct PreInlinerPass : public PassWrapper<PreInlinerPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PreInlinerPass)

  PreInlinerPass() = default;
  PreInlinerPass(const PreInlinerPass &pass)
    : PassWrapper(pass) {}

  void runOnOperation() override {
    IRRewriter builder(&getContext());
    getOperation()->walk([&](NVVM::Barrier0Op op) {
      builder.setInsertionPoint(op);
      builder.replaceOpWithNewOp<polygeist::BarrierOp>(op, ValueRange{});
    });
  }
};

/// After mlir inliner pass done, we should convert `polygeist::BarrierOp`
/// back to `nvvm::Barrier0Op`, or those ops will be eliminated
/// by the polygeist's canonicalizer methods, and may cause wrong semantics.
struct PostInlinerPass : public PassWrapper<PostInlinerPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PostInlinerPass)

  PostInlinerPass() = default;
  PostInlinerPass(const PostInlinerPass &pass)
    : PassWrapper(pass) {}

  void runOnOperation() override {
    IRRewriter builder(&getContext());
    // LLVM aggregate address operations can prevent dialect inlining.
    // Clone single-block device leaves before GPU outlining. Otherwise the
    // barrier pass wraps their return values inside the parallel region.
    bool changed;
    do {
      changed = false;
      SmallVector<func::CallOp> calls;
      getOperation().walk([&](func::CallOp call) { calls.push_back(call); });
      for (auto call : calls) {
        auto callee = getOperation().lookupSymbol<func::FuncOp>(call.getCallee());
        if (!callee || !callee.isPrivate() ||
            !callee->hasAttr("polygeist.device_only_func") ||
            callee->hasAttr("polygeist.kernel_name") ||
            !llvm::hasSingleElement(callee.getBody()))
          continue;
        Block &body = callee.front();
        auto ret = dyn_cast<func::ReturnOp>(body.getTerminator());
        if (!ret || body.getNumArguments() != call.getNumOperands() ||
            callee.walk([&](func::CallOp nested) {
              // External intrinsics have no body and cannot introduce
              // recursion. Leave them for the target instruction lowering.
              auto fn = getOperation().lookupSymbol<func::FuncOp>(nested.getCallee());
              return fn && !fn.isExternal() ? WalkResult::interrupt()
                                            : WalkResult::advance();
            })
                .wasInterrupted())
          continue;
        IRMapping map;
        map.map(body.getArguments(), call.getOperands());
        builder.setInsertionPoint(call);
        for (Operation &op : body.without_terminator())
          builder.clone(op, map);
        SmallVector<Value> results;
        for (Value value : ret.getOperands())
          results.push_back(map.lookup(value));
        builder.replaceOp(call, results);
        changed = true;
      }
    } while (changed);

    // Full, converged logical warps can exchange values
    // through task-private storage. The barrier distributor serializes the
    // stores before the reads, including exchanges nested in uniform loops.
    unsigned width = 0, threads = 0;
    const char *widthText = std::getenv("CUDA2BANG_COOPERATIVE_WIDTH");
    const char *block = std::getenv("POLYGEIST_GPU_KERNEL_BLOCK_SIZE");
    if (widthText && block && !StringRef(widthText).getAsInteger(10, width) &&
        !StringRef(block).getAsInteger(10, threads) && width > 1 &&
        (threads == width || (width == 32 && threads && threads % 32 == 0)) &&
        width <= 32 && llvm::isPowerOf2_32(width)) {
      SmallVector<func::CallOp> exchanges;
      getOperation().walk([&](func::CallOp call) {
        if ((call.getCallee().starts_with("__nvvm_shfl_sync_bfly_") ||
             call.getCallee().starts_with("__nvvm_shfl_sync_idx_") ||
             call.getCallee().starts_with("__nvvm_shfl_sync_down_") ||
             call.getCallee().starts_with("__nvvm_shfl_sync_up_")) &&
            call.getNumOperands() == 4 && call.getNumResults() == 1)
          exchanges.push_back(call);
      });
      for (auto call : exchanges) {
        auto fn = call->getParentOfType<func::FuncOp>();
        auto loc = call.getLoc();
        auto value = call.getOperand(1);
        builder.setInsertionPointToStart(&fn.front());
        auto type = MemRefType::get({int64_t(threads)}, value.getType(), {}, 5);
        auto scratch = builder.create<memref::AllocaOp>(loc, type);
        auto tid = builder.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
        builder.setInsertionPoint(call);
        auto lane = builder.create<arith::IndexCastOp>(
            loc, builder.getI32Type(), tid);
        Value partner;
        if (call.getCallee().starts_with("__nvvm_shfl_sync_idx_")) {
          auto mask = builder.create<arith::ConstantIntOp>(loc, width - 1, 32);
          auto high = builder.create<arith::ConstantIntOp>(loc, -int(width), 32);
          auto base = builder.create<arith::AndIOp>(loc, lane, high);
          auto src = builder.create<arith::AndIOp>(loc, call.getOperand(2), mask);
          partner = builder.create<arith::OrIOp>(loc, base, src);
        } else if (call.getCallee().starts_with("__nvvm_shfl_sync_up_") ||
                   call.getCallee().starts_with("__nvvm_shfl_sync_down_")) {
          bool down = call.getCallee().starts_with("__nvvm_shfl_sync_down_");
          auto mask = builder.create<arith::ConstantIntOp>(loc, width - 1, 32);
          auto local = builder.create<arith::AndIOp>(loc, lane, mask);
          auto delta = call.getOperand(2);
          // Check distance to the segment edge before adding the offset.
          // Out-of-range shuffles return the calling lane's own value.
          Value room = local;
          if (down)
            room = builder.create<arith::SubIOp>(loc, mask, local);
          auto valid = builder.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::uge, room, delta);
          Value source;
          if (down)
            source = builder.create<arith::AddIOp>(loc, lane, delta);
          else
            source = builder.create<arith::SubIOp>(loc, lane, delta);
          auto shift = builder.create<arith::SelectOp>(loc, valid, source, lane);
          shift->setAttr("cvmcc.shift_width", builder.getI32IntegerAttr(width));
          partner = shift;
        } else {
          // One logical segment per warp. An out-of-segment XOR returns
          // the calling lane, including in the last warp of a block.
          auto delta = call.getOperand(2);
          auto limit = builder.create<arith::ConstantIntOp>(loc, width, 32);
          auto zero = builder.create<arith::ConstantIntOp>(loc, 0, 32);
          auto valid = builder.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::ult, delta, limit);
          auto safe = builder.create<arith::SelectOp>(loc, valid, delta, zero);
          auto exchange = builder.create<arith::XOrIOp>(loc, lane, safe);
          exchange->setAttr("cvmcc.xor_width", builder.getI32IntegerAttr(width));
          partner = exchange;
        }
        auto index = builder.create<arith::IndexCastOp>(
            loc, builder.getIndexType(), partner);
        builder.create<memref::StoreOp>(loc, value, scratch, ValueRange{tid});
        auto sync = [&]() {
          auto barrier = builder.create<NVVM::Barrier0Op>(loc);
          if (threads > width)
            barrier->setAttr("cvmcc.warp", builder.getUnitAttr());
        };
        sync();
        auto loaded = builder.create<memref::LoadOp>(loc, scratch, ValueRange{index});
        sync();
        builder.replaceOp(call, loaded.getResult());
      }
    }

    // Step 1: Convert `polygeist::BarrierOp` back to `nvvm::Barrier0`
    getOperation()->walk([&](polygeist::BarrierOp op) {
      builder.setInsertionPoint(op);
      builder.replaceOpWithNewOp<NVVM::Barrier0Op>(op);
    });

    // Step 2: Mark the cuda kernel function as public, to avoid be removed 
    // by SymbolDCE pass.
    getOperation()->walk([](func::FuncOp funcOp) {
      if (funcOp.getCallableRegion()) {
        auto linkageAttr = funcOp->getAttrOfType<LLVM::LinkageAttr>("llvm.linkage");
        if (linkageAttr && linkageAttr.getLinkage() == LLVM::Linkage::External) {
          funcOp.setVisibility(mlir::SymbolTable::Visibility::Public);
        }
      }
    });
  }
};

}

std::unique_ptr<Pass> mlir::npu::createPreInlinerPass() {
  return std::make_unique<PreInlinerPass>();
}

std::unique_ptr<Pass> mlir::npu::createPostInlinerPass() {
  return std::make_unique<PostInlinerPass>();
}