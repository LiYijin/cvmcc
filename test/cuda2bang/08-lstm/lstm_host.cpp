#include "cnrt.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

#include "lstm_kernel.h"

using namespace lstm;

#pragma pack(push, 1)
struct WaveKernelParams {
  uint64_t d_model_params;
  uint64_t d_cell_params;
  int step_start_num;
  int layer_start_num;
};
#pragma pack(pop)

typedef uint64_t CNdeviceptr;

extern void gemv(float *, float *, float *);
extern void solve(CellState *, CellState *, CellTemp *, CellTemp *,
                  CellModel *);

class Wave {
public:
  explicit Wave();
  void InitCellParams(void *d_cell_params);
  void Compute(CNdeviceptr d_model_params, CNdeviceptr d_cell_params,
               int step_idx, int cell_idx, int wave_size);
  void Finalize();
  void Gemv(CellState *d_input1, CellTemp *d_temp1, float *weights1,
            int gate_num, int wave_size);
};

class WavefrontLSTM {
public:
  explicit WavefrontLSTM(const std::vector<float> &src_model);
  bool Initialize(const std::vector<float> &input);
  void Solve();
  bool Fetch(std::vector<float> &output);
  void Finalize();

private:
  Wave wave_;
  CNdeviceptr d_model_params_;
  CNdeviceptr d_cell_params_;
  CNdeviceptr d_input_;
  CNdeviceptr d_output_;
};

std::vector<float> ReadFloatFromFile(const std::string &path) {
  std::ifstream in_file(path);
  in_file.setf(std::ios::fixed, std::ios::floatfield);
  return std::vector<float>(std::istream_iterator<float>(in_file),
                            std::istream_iterator<float>());
}

// prepare weights
void transpose(float *weights) {
  constexpr int N = kHiddenSize, K = kHiddenSize;
  std::vector<float> temp(N * K);
  // transpose
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < K; ++j) {
      temp[i * K + j] = weights[j * N + i];
    }
  }
  // align
  int idx = 0;
  int align_16 = N / (16 * 4);
  for (int i = 0; i < 16 * 4; i += 4) {
    for (int k = 0; k < align_16; ++k) {
      for (int m = 0; m < 4; ++m) {
        for (int j = 0; j < K; ++j) {
          weights[idx++] = temp[(i + k * 16 * 4 + m) * K + j];
        }
      }
    }
  }
}

int main() {
  auto model = ReadFloatFromFile("data/model_params.txt");
  auto input = ReadFloatFromFile("data/input_params.txt");
  auto expect_result = ReadFloatFromFile("data/expect_results.txt");
  std::vector<float> output(expect_result.size());
  auto network = new WavefrontLSTM(model);

  network->Initialize(input);
  network->Solve();
  network->Fetch(output);

  double diff = 0;
  for (unsigned int i = 0; i < expect_result.size(); ++i) {
    diff += std::abs(output[i] - expect_result[i]);
  }
  double avg_diff = diff / expect_result.size();
  std::cout << "Average diff: " << avg_diff << std::endl;
  if (!(avg_diff < 1e-3)) {
    std::cout << "Result mismatch!" << std::endl;
    return 1;
  }

  int warmup = 10, repeat = 100;
  for (int i = 0; i < warmup; ++i) {
    network->Solve();
  }
  cnrtQueueSync(nullptr);
  auto start = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < repeat; ++i) {
    network->Solve();
  }
  cnrtQueueSync(nullptr);
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> latency = end - start;
  std::cout << "Average time: " << latency.count() / repeat << " ms"
            << std::endl;
  network->Finalize();
  delete network;
  return 0;
}

Wave::Wave() { CNRT_CHECK(cnrtSetDevice(0)); }

void Wave::Finalize() {}

void Wave::Compute(CNdeviceptr d_model_params, CNdeviceptr d_cell_params,
                   int step_idx, int cell_idx, int wave_size) {
  CellState *d_input_w =
      &((CellParams *)d_cell_params)->cell_state_h[cell_idx - 1][step_idx];
  CellState *d_input_u =
      &((CellParams *)d_cell_params)->cell_state_h[cell_idx][step_idx - 1];
  CellTemp *d_gemvw_temp =
      &((CellParams *)d_cell_params)->gemvw_temp[cell_idx - 1];
  CellTemp *d_gemvu_temp =
      &((CellParams *)d_cell_params)->gemvu_temp[cell_idx - 1];
  CellModel *d_model =
      &((ModelParams *)d_model_params)->cell_model[cell_idx - 1];
  CellState *d_output =
      &((CellParams *)d_cell_params)->cell_state_h[cell_idx][step_idx];
  CellState *d_state_c =
      &((CellParams *)d_cell_params)->cell_state_c[cell_idx - 1];

  for (int gate_num = 0; gate_num < kLstmGateNumber; ++gate_num) {
    float *weights_w_ptr = &d_model->weights_w[gate_num][0][0];
    float *weights_u_ptr = &d_model->weights_u[gate_num][0][0];

    Gemv(d_input_w, d_gemvw_temp, weights_w_ptr, gate_num, wave_size);
    Gemv(d_input_u, d_gemvu_temp, weights_u_ptr, gate_num, wave_size);
  }

  cnrtDim3_t dim{(unsigned)(kGemvBlockNumber * wave_size), 1, 1};
  void *args[] = {&d_output, &d_state_c, &d_gemvw_temp, &d_gemvu_temp,
                  &d_model};

  CNRT_CHECK(
      cnrtInvokeKernel((void *)&solve, dim, cnrtFuncTypeBlock, args, 0, NULL));
}

void Wave::Gemv(CellState *d_input1, CellTemp *d_temp1, float *weight1,
                int gate_num, int wave_size) {
  cnrtDim3_t dim{(unsigned)(kGemvBlockNumber * wave_size), 1, 1};

  auto input = d_input1->data;
  auto temp = d_temp1->data[gate_num];

  void *args[] = {&input, &temp, &weight1};
  CNRT_CHECK(
      cnrtInvokeKernel((void *)&gemv, dim, cnrtFuncTypeBlock, args, 0, NULL));
}

void Wave::InitCellParams(void *d_cell_params) {
  CNRT_CHECK(cnrtMemset(
      d_cell_params, 0,
      (sizeof(CellParams::cell_state_h) + sizeof(CellParams::cell_state_c))));
}

WavefrontLSTM::WavefrontLSTM(const std::vector<float> &src_model) {
  auto model = (ModelParams *)src_model.data();
  for (int i = 0; i < kCellNumber; ++i) {
    for (int j = 0; j < kLstmGateNumber; ++j) {
      transpose(&model->cell_model[i].weights_u[j][0][0]);
      transpose(&model->cell_model[i].weights_w[j][0][0]);
    }
  }
  CNRT_CHECK(cnrtMalloc((void **)&d_model_params_, sizeof(ModelParams)));
  CNRT_CHECK(cnrtMalloc((void **)&d_cell_params_, sizeof(CellParams)));
  CNRT_CHECK(cnrtMemcpy((void *)d_model_params_, (void *)src_model.data(),
                        sizeof(ModelParams), cnrtMemcpyHostToDev));

  d_input_ = d_cell_params_ + sizeof(CellState);
  d_output_ = d_cell_params_ + sizeof(CellParams::cell_state_h) -
              kLstmTimestep * sizeof(CellState);
}

bool WavefrontLSTM::Initialize(const std::vector<float> &input) {
  if (input.size() != sizeof(CellState) * kLstmTimestep / sizeof(float)) {
    return false;
  }
  wave_.InitCellParams((void *)d_cell_params_);
  CNRT_CHECK(cnrtMemcpy((void *)d_input_, (void *)input.data(),
                        sizeof(CellState) * kLstmTimestep,
                        cnrtMemcpyHostToDev));
  return true;
}

void WavefrontLSTM::Solve() {
  const int max_wave_size = std::min(kCellNumber, kLstmTimestep);
  const int max_wave_number = kCellNumber + kLstmTimestep - 1;

  for (int wave_idx = 1; wave_idx <= max_wave_number; ++wave_idx) {
    int wave_size = (wave_idx < std::max(kCellNumber, kLstmTimestep))
                        ? std::min(wave_idx, max_wave_size)
                        : (max_wave_size -
                           (wave_idx - std::max(kCellNumber, kLstmTimestep)));
    int step_start_num = (wave_idx < kLstmTimestep) ? wave_idx : kLstmTimestep;
    int layer_start_num =
        (wave_idx < kLstmTimestep) ? 1 : (wave_idx - kLstmTimestep + 1);

    wave_.Compute(d_model_params_, d_cell_params_, step_start_num,
                  layer_start_num, wave_size);
  }
}

bool WavefrontLSTM::Fetch(std::vector<float> &output) {
  if (output.size() != sizeof(CellState) * kLstmTimestep / sizeof(float)) {
    return false;
  }

  CNRT_CHECK(cnrtQueueSync(NULL));
  CNRT_CHECK(cnrtMemcpy((void *)output.data(), (void *)d_output_,
                        sizeof(CellState) * kLstmTimestep,
                        cnrtMemcpyDevToHost));
  return true;
}

void WavefrontLSTM::Finalize() {
  CNRT_CHECK(cnrtFree((void *)d_model_params_));
  CNRT_CHECK(cnrtFree((void *)d_cell_params_));
  wave_.Finalize();
}
