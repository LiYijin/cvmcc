//===- PassDetails.h - NPU pass class details ----------------*- C++ -*-===//
//
// Stuff shared between the different NPU passes.
//
//===----------------------------------------------------------------------===//

// clang-tidy seems to expect the absolute path in the header guard on some
// systems, so just disable it.
// NOLINTNEXTLINE(llvm-header-guard)
#ifndef DIALECT_NPU_PASSES_PASSDETAILS_H
#define DIALECT_NPU_PASSES_PASSDETAILS_H

#include "mlir/Pass/Pass.h"
#include "NPU/Passes/Passes.h"

namespace mlir {
class FunctionOpInterface;
// Forward declaration from Dialect.h
template <typename ConcreteDialect>
void registerDialect(DialectRegistry &registry);
namespace npu {

class NPUDialect;

#define GEN_PASS_CLASSES
#include "NPU/Passes/Passes.h.inc"

} // namespace polygeist
} // namespace mlir

#endif // DIALECT_NPU_PASSES_PASSDETAILS_H
