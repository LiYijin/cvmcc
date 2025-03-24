#ifndef NPU_NPUDIALECT_H
#define NPU_NPUDIALECT_H

#include "mlir/IR/Dialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/TypeID.h"
#include "mlir/IR/Region.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

// Get NPU dialect declaration.
#include "NPU/NPUDialect.h.inc"

//===----------------------------------------------------------------------===//
// NPU Dialect Enum Attributes
//===----------------------------------------------------------------------===//

#include "NPU/NPUEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "NPU/NPUAttributes.h.inc"

// Get NPU Ops classes declaration.
#define GET_OP_CLASSES
#include "NPU/NPU.h.inc"

#endif // NPU_NPUDIALECT_H