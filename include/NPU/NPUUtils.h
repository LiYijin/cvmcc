#pragma once

#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdlib>
#include <string>

namespace mlir::npu {

// Previously, the environment variable `POLYGEIST_GPU_KERNEL_BLOCK_SIZE`
// could not represent a 3-dimensional GPU blockDim. After modification,
// it can be assigned to the form "dimX,dimY,dimZ" and the different dimensions
// are separated by commas, and are compatible with the old form,
// which is equivalent to "dimX,1,1".
static inline mlir::FailureOr<int>
getBlockSize(llvm::SmallVectorImpl<int>& dim) {
  StringRef strref(std::getenv("POLYGEIST_GPU_KERNEL_BLOCK_SIZE"));
  if (strref.empty())
    return mlir::failure();
  
  StringRef head, tail;
  
  std::tie(head, tail) = strref.split(',');
  if (head.empty())
    return failure();
  
  dim.resize(3, 1);
  dim[0] = ::atoi(head.str().c_str());

  if (!tail.empty()) {
    std::tie(head, tail) = tail.split(',');
    if (!head.empty()) dim[1] = ::atoi(head.str().c_str());
    if (!tail.empty()) dim[2] = ::atoi(tail.str().c_str());
  }

  return dim[0] * dim[1] * dim[2];
}

} // namespace mlir::npu