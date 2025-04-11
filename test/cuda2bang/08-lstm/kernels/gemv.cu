#include "../lstm_kernel.h"
#include <cuda_runtime.h>
using namespace lstm;

__global__ void gemv(float *d_input1, float *d_temp1, float *weights1) {
  int warp_idx = threadIdx.x / kThreadsPerWarp;
  int lane_idx = threadIdx.x % kThreadsPerWarp;
  // block中，每个warp的对应lane_idx的线程，算的是同一个col_idx，所以会8个线程算一个col_idx
  // warp中的每个线程进行32次计算，每个线程计算的是不同的col_inx，8个warp合起来计算32个col（最后一步的累加）
  // 8个block合起来计算256个col
  int col_idx = (blockIdx.x % kGemvBlockNumber) * kColumnsPerBlock + lane_idx;

  int wave_idx = blockIdx.x / kGemvBlockNumber;
  float *d_input = d_input1 + wave_idx * kLstmTimestep * sizeof(CellState) / sizeof(float);
  float *d_temp = d_temp1 + wave_idx * sizeof(CellTemp) / sizeof(float);
  float *weights = weights1 + wave_idx * sizeof(CellModel) / sizeof(float);

  if (warp_idx == 0) {
    d_temp[col_idx] = 0.000000e+00f;
  }
  __syncthreads();

  float temp = 0.000000e+00f;
  int row_start_idx = kRowsPerWarp * warp_idx;
  int row_end_idx = row_start_idx + kRowsPerWarp;
  for (int row_idx = row_start_idx; row_idx < row_end_idx; ++row_idx) {
    float input_data = d_input[row_idx];
    temp = weights[row_idx * kHiddenSize + col_idx] * input_data + temp;
  }

  atomicAdd(&d_temp[col_idx], temp);
  
}
