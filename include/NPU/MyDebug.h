#ifndef NPU_MYDEBUG_H
#define NPU_MYDEBUG_H

#define DEBUG

#ifdef DEBUG
#define ICT_DEBUG(x) llvm::errs() << "[ict-debug] " << x << "\n"
#define ICT_ERROR(x) llvm::errs() << "[ict-error] " << x << "\n"
#else
#define ICT_DEBUG(x)
#define ICT_ERROR(x)
#endif // DEBUG

#define CHECK_NULLPTR(x)                                                       \
  if (x == nullptr) {                                                          \
    ICT_ERROR("nullptr! in " << __FILE__ << ":" << __LINE__);                  \
    exit(-1);                                                                  \
  }

#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Block.h"

void printOpNesting(mlir::Operation *op);
void printOperation(mlir::Operation *op, int indent);
void printRegion(mlir::Region &region, int indent);
void printBlock(mlir::Block &block, int indent);
void printIndent(int indent);

#endif // NPU_MYDEBUG_H