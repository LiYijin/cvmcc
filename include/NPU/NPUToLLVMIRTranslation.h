//==========- NPUToLLVMIRTranslation.h - NPU to LLVM IR --*- C++ -*-==========//
//
// This provides registration calls for NPU dialect to LLVM IR translation.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_NPUTOLLVMIRTRANSLATION_H
#define NPU_NPUTOLLVMIRTRANSLATION_H

namespace mlir {

class DialectRegistry;
class MLIRContext;

/// Register the NPU dialect and the translation from it to the LLVM IR in
/// the given registry;
void registerNPUDialectTranslation(DialectRegistry &registry);

/// Register the NPU dialect and the translation from it in the registry
/// associated with the given context.
void registerNPUDialectTranslation(MLIRContext &context);

} // namespace mlir

#endif // NPU_NPUTOLLVMIRTRANSLATION_H