
enum LSTMScaleParams {
  kHiddenSize = 256,
};

enum LSTMKernelScaleParams {
  kThreadsPerWarp = 256, // 32,
  kWarpsPerBlock = 1, // 8,
  kColumnsPerBlock = kThreadsPerWarp,
  kGemvBlockNumber = kHiddenSize / kColumnsPerBlock,
  kRowsPerWarp = kHiddenSize / kWarpsPerBlock,
};

// before launch gemv, should calculate the gate_num, then get the float* argument.
__global__ void gemv(float *d_input, float *d_temp, float *weights) {
  int warp_idx = threadIdx.x / kThreadsPerWarp;
  int lane_idx = threadIdx.x % kThreadsPerWarp;
  // block中，每个warp的对应lane_idx的线程，算的是同一个col_idx，所以会8个线程算一个col_idx
  // warp中的每个线程进行32次计算，每个线程计算的是不同的col_inx，8个warp合起来计算32个col（最后一步的累加）
  // 8个block合起来计算256个col
  int col_idx = (blockIdx.x % kGemvBlockNumber) * kColumnsPerBlock + lane_idx;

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
