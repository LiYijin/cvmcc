#include "../lstm_kernel.h"
#include <cuda_runtime.h>
using namespace lstm;

__device__ static inline float sigmoid(float x) {
  return 1.000000e+00f / (1.000000e+00f + exp(0.000000e+00f - x));
}

__global__ void solve(CellState *d_output1, CellState *d_state_c1,
                      CellTemp *d_gevmw_temp1, CellTemp *d_gevmu_temp1,
                      CellModel *d_model1) {
  const int warp_idx = threadIdx.x / kThreadsPerWarp;
  const int lane_idx = threadIdx.x % kThreadsPerWarp;
  const int col_idx =
      (blockIdx.x % kGemvBlockNumber) * kColumnsPerBlock + lane_idx;

  const int wave_idx = blockIdx.x / kGemvBlockNumber;
  CellState *d_output = d_output1 + wave_idx * (kLstmTimestep + 1) - wave_idx;
  CellState *d_state_c = d_state_c1 + wave_idx;
  CellTemp *d_gevmw_temp = d_gevmw_temp1 + wave_idx;
  CellTemp *d_gevmu_temp = d_gevmu_temp1 + wave_idx;
  CellModel *d_model = d_model1 + wave_idx;

  // 一共有8个block，每个block8个warp；但一共只有256个col（hidden_size），所以每个block只计算32个col，
  // 8个block合起来计算256个col；因为要保证每个block的工作量一样
  if (warp_idx == 0) {
    float input_gate_x = d_gevmw_temp->data[0][col_idx] +
                         d_gevmu_temp->data[0][col_idx] +
                         d_model->bias[0][col_idx];
    float input_gate_y = d_gevmw_temp->data[1][col_idx] +
                         d_gevmu_temp->data[1][col_idx] +
                         d_model->bias[1][col_idx];
    float forget_gate = d_gevmw_temp->data[2][col_idx] +
                        d_gevmu_temp->data[2][col_idx] +
                        d_model->bias[2][col_idx];
    float output_gate = d_gevmw_temp->data[3][col_idx] +
                        d_gevmu_temp->data[3][col_idx] +
                        d_model->bias[3][col_idx];
    input_gate_x = sigmoid(input_gate_x);
    input_gate_y = tanh(input_gate_y);
    output_gate = sigmoid(output_gate);
    forget_gate =
        sigmoid(forget_gate + 1.000000e+00f) * d_state_c->data[col_idx];
    d_state_c->data[col_idx] = (input_gate_x * input_gate_y + forget_gate);
    d_output->data[col_idx] = (tanh(d_state_c->data[col_idx])) * output_gate;
  }
}

