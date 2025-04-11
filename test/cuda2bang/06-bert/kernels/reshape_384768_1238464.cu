#include <cuda_runtime.h>
#include "cuda_op.h"

__global__ void reshape_384768_1238464(float *input, float *output)
{
  enum
  {
    kBlockRowTiles = kBlockRowWarps * kGemmK1WarpRowTiles, // 2
    kBlockColTiles = kBlockColWarps * kGemmK1WarpColTiles, // 6
    kThreads = kBlockRowWarps * kBlockColWarps * kWarpSize, // 128

    kStoreCLanesPerRow =
        kWmmaM * kBlockRowTiles / (sizeof(float) / sizeof(float)), // 16 * 2 / 4 = 8
    kStoreCColsPerIter = kThreads / kStoreCLanesPerRow, // 128 / 8 = 16
  };

  const int row_block_id = blockIdx.x % (kHiddenDim / kBlockRowTiles / kWmmaM); // blockIdx.x % (768 / 2 / 16) = blockIdx.x % 24
  const int col_block_id = blockIdx.x / (kHiddenDim / kBlockRowTiles / kWmmaM); // blockIdx.x / 24
  const int reshape_dst_stride = kStoreCColsPerIter * kHeadSize; // 16 * 64 = 1024
  const int reshape_src_stride = kStoreCColsPerIter * kHiddenDim; // 16 * 768

  float *reshape_dst_base =
      (float *)output + (row_block_id / 2) * kHeadSize * kSeqLength +
      (row_block_id % 2) * kBlockRowTiles * kWmmaM +
      (col_block_id * kBlockColTiles * kWmmaN +
       threadIdx.x / kStoreCLanesPerRow) *
          kHeadSize +
      (threadIdx.x & (kStoreCLanesPerRow - 1)) * sizeof(float) / sizeof(float);
  float *reshape_src_base =
      (float *)input + row_block_id * kBlockRowTiles * kWmmaM +
      (col_block_id * kBlockColTiles * kWmmaN +
       threadIdx.x / kStoreCLanesPerRow) *
          kHiddenDim +
      (threadIdx.x & (kStoreCLanesPerRow - 1)) * sizeof(float) / sizeof(float);
#pragma unroll
  for (int i = 0; i < kBlockColTiles * kWmmaN / kStoreCColsPerIter; ++i)
  {
    *(float*)(reshape_dst_base + i * reshape_dst_stride) =
        *(float *)(reshape_src_base + i * reshape_src_stride);
  }
}
