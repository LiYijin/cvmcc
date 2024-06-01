//===- GPUNPULowering.h - Convert GPU and others to LLVM Dialect ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef POLYGEIST_PASSES_GPUNPULOWERGING_H
#define POLYGEIST_PASSES_GPUNPULOWERGING_H

#include "mlir/IR/PatternMatch.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"

namespace mlir {
class Pass;


/// Collect a set of patterns to lower GPU and other dialect ops to LLVM
/// dialect.
void populateGPUFuncToLLVMPatterns(RewritePatternSet &patterns, LLVMTypeConverter &typeConverter,
                                    std::string gpuTarget);


void populateNVLibCallToLLVMConversionPatterns(LLVMTypeConverter &typeConverter,
                                             RewritePatternSet &patterns);

} // namespace mlir

#endif // POLYGEIST_PASSES_GPUNPULOWERGING_H
