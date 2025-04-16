#include "cnrt.h"
#include <chrono>
#include <fstream>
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

extern void gemv(float*, float*, float*);
extern void solve(CellState*, CellState*, CellTemp*, CellTemp*, CellModel*);

class Wave {
public:
  explicit Wave();
  void InitCellParams(void * d_cell_params);
  void Compute(CNdeviceptr d_model_params, CNdeviceptr d_cell_params,
	       int step_idx, int cell_idx, int wave_size);
  void Finalize();
  void Gemv(CellState *d_input1, CellTemp *d_temp1,
            float *weights1, int gate_num, int wave_size);
};

class WavefrontLSTM {
public:
  explicit WavefrontLSTM(const std::vector<float>& src_model);
  bool Initialize(const std::vector<float>& input);
  void Solve();
  bool Fetch(std::vector<float>& output);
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

int main() {
  auto model = ReadFloatFromFile("data/model_params.txt");
  auto input = ReadFloatFromFile("data/input_params.txt");
  auto expect_result = ReadFloatFromFile("data/expect_results.txt");
  std::vector<float> output(expect_result.size());
  auto network = new WavefrontLSTM(model);

  network->Initialize(input);
  network->Solve();
  network->Fetch(output);
  if (!std::equal(output.begin(), output.end(), expect_result.begin(), [](float a, float b) {
        return std::abs(a - b) < 1e-2;
      })) {
    printf("Result mismatch!\n");
    return 1;
  }

  enum { kWarmUp = 10, kLoop = 100 };
  // Warm-up, 100 times
  for (int i = 0; i < kWarmUp; i++) {
    network->Solve();
  }
  double min_ms = std::numeric_limits<double>::max();
  double max_ms = std::numeric_limits<double>::min();
  double total_ms = 0.00000f;
  for (int i = 0; i < kLoop; i++) {
    cnrtQueueSync(NULL);
    auto start = std::chrono::steady_clock::now();
    network->Solve();
    cnrtQueueSync(NULL);
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::milli> elapsed = end - start;
    double iteration_ms = elapsed.count();
    printf("Iteration time %f ms\n", iteration_ms);
    min_ms = std::min(iteration_ms, min_ms);
    max_ms = std::max(iteration_ms, max_ms);
    total_ms = total_ms + iteration_ms;
  }
  printf("Sumamry: [min, max, mean] = [%f, %f, %f] ms\n", min_ms, max_ms,
         total_ms / kLoop);
  network->Finalize();
}

Wave::Wave() {
  CNRT_CHECK(cnrtSetDevice(0));
}

void Wave::Finalize() { }

void Wave::Compute(CNdeviceptr d_model_params, CNdeviceptr d_cell_params,
		   int step_idx, int cell_idx, int wave_size) {
  CellState *d_input_w =
	&((CellParams*)d_cell_params)->cell_state_h[cell_idx - 1][step_idx];
  CellState *d_input_u =
    	&((CellParams*)d_cell_params)->cell_state_h[cell_idx][step_idx - 1];
  CellTemp *d_gemvw_temp =
	&((CellParams*)d_cell_params)->gemvw_temp[cell_idx - 1];
  CellTemp *d_gemvu_temp =
	&((CellParams*)d_cell_params)->gemvu_temp[cell_idx - 1];
  CellModel *d_model =
	&((ModelParams*)d_model_params)->cell_model[cell_idx -1];
  CellState *d_output =
  	&((CellParams*)d_cell_params)->cell_state_h[cell_idx][step_idx];
  CellState *d_state_c = 
	&((CellParams*)d_cell_params)->cell_state_c[cell_idx - 1];

  for (int gate_num = 0; gate_num < kLstmGateNumber; ++gate_num) {
    float *weights_w_ptr = &d_model->weights_w[gate_num][0][0];
    float *weights_u_ptr = &d_model->weights_u[gate_num][0][0];

    Gemv(d_input_w, d_gemvw_temp, weights_w_ptr, gate_num, wave_size);
    Gemv(d_input_u, d_gemvu_temp, weights_u_ptr, gate_num, wave_size);
  }

  cnrtDim3_t dim{1, 1, 1};
  dim.x = kGemvBlockNumber * wave_size;
  void *args[] = {
  	&d_output, &d_state_c, &d_gemvw_temp, &d_gemvu_temp, &d_model
  };

  CNRT_CHECK(cnrtInvokeKernel((void*)&solve, dim, cnrtFuncTypeBlock, args, 0, NULL));
}

void Wave::Gemv(CellState *d_input1, CellTemp *d_temp1,
		float *weight1, int gate_num, int wave_size) {
  cnrtDim3_t dim{kGemvBlockNumber * wave_size, 1, 1};

  auto input = d_input1->data;
  auto temp = d_temp1->data[gate_num];
  
  void *args[] = { &input, &temp, &weight1 };
  CNRT_CHECK(cnrtInvokeKernel((void*)&gemv, dim, cnrtFuncTypeBlock, args, 0, NULL));
}

void Wave::InitCellParams(void *d_cell_params) {
  CNRT_CHECK(cnrtMemset(
      d_cell_params, 0,
      (sizeof(CellParams::cell_state_h) + sizeof(CellParams::cell_state_c))));
}

WavefrontLSTM::WavefrontLSTM(const std::vector<float>& src_model) {
  CNRT_CHECK(cnrtMalloc((void**)&d_model_params_, sizeof(ModelParams)));
  CNRT_CHECK(cnrtMalloc((void**)&d_cell_params_, sizeof(CellParams)));
  CNRT_CHECK(
      cnrtMemcpy((void*)d_model_params_, (void*)src_model.data(),
		 sizeof(ModelParams), cnrtMemcpyHostToDev));

  d_input_ = d_cell_params_ + sizeof(CellState);
  d_output_ = d_cell_params_ + sizeof(CellParams::cell_state_h) -
              kLstmTimestep * sizeof(CellState);
}

bool WavefrontLSTM::Initialize(const std::vector<float>& input) {
  if (input.size() != sizeof(CellState) * kLstmTimestep / sizeof(float)) {
    return false;
  }
  wave_.InitCellParams((void*)d_cell_params_);
  CNRT_CHECK(
      cnrtMemcpy((void*)d_input_, (void*)input.data(), sizeof(CellState) * kLstmTimestep,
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

    wave_.Compute(d_model_params_, d_cell_params_, step_start_num, layer_start_num,
		  wave_size);
  }
}

bool WavefrontLSTM::Fetch(std::vector<float>& output) {
  if (output.size() != sizeof(CellState) * kLstmTimestep / sizeof(float)) {
    return false;
  }

  CNRT_CHECK(cnrtQueueSync(NULL));
  CNRT_CHECK(cnrtMemcpy((void*)output.data(), (void*)d_output_,
                        sizeof(CellState) * kLstmTimestep,
                        cnrtMemcpyDevToHost));
  return true;
}

void WavefrontLSTM::Finalize() {
  CNRT_CHECK(cnrtFree((void*)d_model_params_));
  CNRT_CHECK(cnrtFree((void*)d_cell_params_));
  wave_.Finalize();
}
