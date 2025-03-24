//===- NPUTransforms.h - Transforms inside NPU Dialect ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef NPU_PASSES_NPUTRANSFORMS_H
#define NPU_PASSES_NPUTRANSFORMS_H

#include "mlir/IR/PatternMatch.h"

namespace mlir {
class Pass;

#include "mlir/Conversion/Passes.h.inc"

/// Collect a set of patterns to simplify NPU dialect ops.
void populateNPUTransformsPatterns(RewritePatternSet &patterns,
                                   MLIRContext &ctx);
} // namespace mlir

#endif // NPU_PASSES_NPUTRANSFORMS_H