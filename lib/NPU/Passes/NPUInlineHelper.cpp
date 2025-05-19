//===- NPUInlineHelper.cpp - Pre/Post Inliner Transformations -----------------------===//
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
#include "mlir/IR/PatternMatch.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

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