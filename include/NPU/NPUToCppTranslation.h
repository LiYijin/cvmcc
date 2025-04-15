//==========- NPUToCPPTranslation.h - NPU to LLVM IR --*- C++ -*-==========//
//
// This provides registration calls for NPU dialect to LLVM IR translation.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_NPUTOCPPTRANSLATION_H
#define NPU_NPUTOCPPTRANSLATION_H

#include "mlir/Support/LogicalResult.h"
#include "mlir/IR/Operation.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::npu {

mlir::LogicalResult translateToCpp(mlir::Operation *op, llvm::raw_ostream &os);

} // namespace mlir::npu

#endif // NPU_NPUTOCPPTRANSLATION_H