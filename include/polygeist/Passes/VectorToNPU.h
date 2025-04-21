//===- VectorToNPU.h - Convert vector to NPU dialect ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef POLYGEIST_PASSES_VECTORTONPU_H
#define POLYGEIST_PASSES_VECTORTONPU_H

#include "mlir/IR/PatternMatch.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"

namespace mlir {
class Pass;

#include "mlir/Conversion/Passes.h.inc"

/// Collect a set of patterns to lower Vector ops to NPU ops that map to LLVM
/// intrinsics.
void populateVectorToNPUPatterns(RewritePatternSet &patterns,
        MLIRContext &ctx, const LLVMTypeConverter &typeConverter);

void populateLowerToEmitCPatterns(RewritePatternSet &patterns,
        MLIRContext &ctx, const TypeConverter &typeConverter);

} // namespace mlir

#endif // POLYGEIST_PASSES_VECTORTONPU_H
