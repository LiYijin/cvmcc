#include <cuda_runtime.h>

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

__device__ static inline float sigmoid(float x) {
  return 1.000000e+00f / (1.000000e+00f + exp(0.000000e+00f - x));
}

// output: float[hidden_size](i.e.col_size)
// state_c: float[hidden_size](i.e.col_size)
// gemvw_0/1/2/3: float[hidden_size]
// gemvu_0/1/2/3: float[hidden_size]
// bias_0/1/2/3: float[hidden_size]
__global__ void solve(float *output, float *state_c,
                      float *gemvw_0, float *gemvw_1, float *gemvw_2, float *gemvw_3,
                      float *gemvu_0, float *gemvu_1, float *gemvu_2, float *gemvu_3,
                      float *bias_0, float *bias_1, float *bias_2, float *bias_3) {
  const int warp_idx = threadIdx.x / kThreadsPerWarp;
  const int lane_idx = threadIdx.x % kThreadsPerWarp;
  const int col_idx =
      (blockIdx.x % kGemvBlockNumber) * kColumnsPerBlock + lane_idx;

  // 一共有8个block，每个block8个warp；但一共只有256个col（hidden_size），所以每个block只计算32个col，
  // 8个block合起来计算256个col；因为要保证每个block的工作量一样
  if (warp_idx == 0) {
    float input_gate_x = gemvw_0[col_idx] + gemvu_0[col_idx] + bias_0[col_idx];
    float input_gate_y = gemvw_1[col_idx] + gemvu_1[col_idx] + bias_1[col_idx];
    float forget_gate = gemvw_2[col_idx] + gemvu_2[col_idx] + bias_2[col_idx];
    float output_gate = gemvw_3[col_idx] + gemvu_3[col_idx] + bias_3[col_idx];
    input_gate_x = sigmoid(input_gate_x);
    input_gate_y = tanh(input_gate_y);
    output_gate = sigmoid(output_gate);
    forget_gate =
        sigmoid(forget_gate + 1.000000e+00f) * state_c[col_idx];
    state_c[col_idx] = (input_gate_x * input_gate_y + forget_gate);
    output[col_idx] = (tanh(state_c[col_idx])) * output_gate;
  }
}
