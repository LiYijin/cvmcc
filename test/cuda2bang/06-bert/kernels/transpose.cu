#include <cuda_runtime.h>
#include "cuda_op.h"

__global__ void transpose(float *src, float *dst)
{
  enum
  {
    kBlockRowTiles = kBlockRowWarps /*2*/ * kGemmK3WarpRowTiles /*2*/,
    kBlockColTiles = kBlockColWarps /*2*/ * kGemmK3WarpColTiles /*2*/,
    kThreads = kBlockRowWarps * kBlockColWarps * kWarpSize, // 2 * 2 * 32 = 128
    kStoreCLanesPerRow = // 64
        kWmmaM /*16*/ * kBlockRowTiles /*4*/ / (sizeof(float) / sizeof(float)),
    kStoreCColsPerIter = kThreads / kStoreCLanesPerRow, // 128
  };

  const int batch_stride = kSeqLength / kBlockColTiles / kWmmaN; // 384/4/16 = 6
  const int batched_id = blockIdx.x / batch_stride;
  const int col_block_id = blockIdx.x % batch_stride;
  const int reshape_dst_stride = kStoreCColsPerIter * kHiddenDim; // 128 * (12*64) = 128 * 768
  const int reshape_src_stride = kStoreCColsPerIter * kHeadSize; // 128 * 64

  float *reshape_dst_base =
      (float *)dst + batched_id * kHeadSize +
      (col_block_id * kBlockColTiles * kWmmaN +
       threadIdx.x / kStoreCLanesPerRow) *
          kHiddenDim +
      (threadIdx.x & (kStoreCLanesPerRow - 1)) * sizeof(float) / sizeof(float);
  float *reshape_src_base =
      (float *)src + batched_id * kSeqLength * kHeadSize +
      (col_block_id * kBlockColTiles * kWmmaN +
       threadIdx.x / kStoreCLanesPerRow) *
          kHeadSize +
      (threadIdx.x & (kStoreCLanesPerRow - 1)) * sizeof(float) / sizeof(float);

#pragma unroll
  for (int i = 0; i < kBlockColTiles * kWmmaN / kStoreCColsPerIter; ++i)
  {
    *(float *)(reshape_dst_base + i * reshape_dst_stride) =
        *(float *)(reshape_src_base + i * reshape_src_stride);
  }
}
