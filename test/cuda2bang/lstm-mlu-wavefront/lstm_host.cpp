#include "cnrt.h"
#include "gtest/gtest.h"
#include <absl/types/span.h>
#include <fstream>
#include <chrono>

#include "lstm_kernel.h"

using namespace lstm;

#pragma pack(push, 1)
struct WaveKernelParams
{
  uint64_t d_model_params;
  uint64_t d_cell_params;
  int step_start_num;
  int layer_start_num;
};
#pragma pack(pop)

typedef uint64_t CNdeviceptr;

class Wave
{
public:
  explicit Wave();
  void InitCellParams(void *d_cell_params);
  void Compute(CNdeviceptr d_model_params, CNdeviceptr d_cell_params,
               int step_idx, int cell_idx, int wave_size);
  void Finalize();
  void Gemv(CellState *d_input1, CellTemp *d_temp1,
            float *weights1, int gate_num, int wave_size);
};

class WavefrontLSTM
{
public:
  explicit WavefrontLSTM(absl::Span<const float> src_model);
  bool Initialize(absl::Span<const float> input);
  void Solve();
  bool Fetch(absl::Span<float> output);
  void Finalize();

private:
  Wave wave_;
  CNdeviceptr d_model_params_;
  CNdeviceptr d_cell_params_;
  CNdeviceptr d_input_;
  CNdeviceptr d_output_;
};

void wave_compute(ModelParams *d_model_params,
                  CellParams *d_cell_params, int step_start_num,
                  int layer_start_num);

std::vector<float> ReadFloatFromFile(const std::string &path)
{
  std::ifstream in_file(path);
  in_file.setf(std::ios::fixed, std::ios::floatfield);
  return std::vector<float>(std::istream_iterator<float>(in_file),
                            std::istream_iterator<float>());
}

TEST(TestLSTM, test_wavefront_lstm)
{
  auto model = ReadFloatFromFile("../lstm-mlu/model_params.txt");
  auto input = ReadFloatFromFile("../lstm-mlu/input_params.txt");
  auto expect_result = ReadFloatFromFile("../lstm-mlu/expect_results.txt");
  std::vector<float> output_result_buffer(expect_result.size());
  absl::Span<float> output(output_result_buffer);
  auto network = new WavefrontLSTM(model);

  ASSERT_TRUE(network->Initialize(input));
  network->Solve();
  ASSERT_TRUE(network->Fetch(output));
  for (unsigned int i = 0; i < expect_result.size(); ++i)
  {
    ASSERT_NEAR(output[i], expect_result[i], 1e-2);
  }

#if 1
  enum
  {
    kWarmUp = 10,
    kLoop = 100
  };
  // Warm-up, 100 times
  for (int i = 0; i < kWarmUp; i++)
  {
    network->Initialize(input);
    network->Solve();
    network->Fetch(output);
  }
  double min_ms = std::numeric_limits<double>::max();
  double max_ms = std::numeric_limits<double>::min();
  double total_ms = 0.00000f;
  for (int i = 0; i < kLoop; i++)
  {
    auto start = std::chrono::steady_clock::now();
    network->Initialize(input);
    network->Solve();
    network->Fetch(output);
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::micro> elapsed = end - start;
    double iteration_ms = elapsed.count();
    printf("Iteration time %f us\n", iteration_ms);
    min_ms = std::min(iteration_ms, min_ms);
    max_ms = std::max(iteration_ms, max_ms);
    total_ms = total_ms + iteration_ms;
  }
  printf("Sumamry: [min, max, mean] = [%f, %f, %f] us\n", min_ms, max_ms,
         total_ms / kLoop);
#endif
  network->Finalize();
}

Wave::Wave()
{
  CNRT_CHECK(cnrtSetDevice(0));
}

void Wave::Finalize() {}

void Wave::Compute(CNdeviceptr d_model_params, CNdeviceptr d_cell_params,
                   int step_idx, int cell_idx, int wave_size)
{
  cnrtDim3_t dim{wave_size, 1, 1};

  void *args1[] = {
      &d_model_params, &d_cell_params, &step_idx, &cell_idx};
  CNRT_CHECK(cnrtInvokeKernel((void *)&gemv, dim, cnrtFuncTypeBlock, args1, 0, NULL));

  void *args2[] = {
    &d_model_params, &d_cell_params, &step_idx, &cell_idx};
  CNRT_CHECK(cnrtInvokeKernel((void *)&solve, dim, cnrtFuncTypeBlock, args2, 0, NULL));
}

void Wave::Gemv(CellState *d_input1, CellTemp *d_temp1,
                float *weight1, int gate_num, int wave_size)
{
  cnrtDim3_t dim{wave_size, 1, 1};

  auto input = d_input1->data;
  auto temp = d_temp1->data[gate_num];

  void *args[] = {&input, &temp, &weight1};
  CNRT_CHECK(cnrtInvokeKernel((void *)&gemv, dim, cnrtFuncTypeBlock, args, 0, NULL));
}

void Wave::InitCellParams(void *d_cell_params)
{
  CNRT_CHECK(cnrtMemset(
      d_cell_params, 0,
      (sizeof(CellParams::cell_state_h) + sizeof(CellParams::cell_state_c))));
}

WavefrontLSTM::WavefrontLSTM(absl::Span<const float> src_model)
{
  CNRT_CHECK(cnrtMalloc((void **)&d_model_params_, sizeof(ModelParams)));
  CNRT_CHECK(cnrtMalloc((void **)&d_cell_params_, sizeof(CellParams)));
  CNRT_CHECK(
      cnrtMemcpy((void *)d_model_params_, (void *)src_model.data(),
                 sizeof(ModelParams), cnrtMemcpyHostToDev));

  d_input_ = d_cell_params_ + sizeof(CellState);
  d_output_ = d_cell_params_ + sizeof(CellParams::cell_state_h) -
              kLstmTimestep * sizeof(CellState);
}

bool WavefrontLSTM::Initialize(absl::Span<const float> input)
{
  if (input.size() != sizeof(CellState) * kLstmTimestep / sizeof(float))
  {
    return false;
  }
  wave_.InitCellParams((void *)d_cell_params_);
  CNRT_CHECK(
      cnrtMemcpy((void *)d_input_, (void *)input.data(), sizeof(CellState) * kLstmTimestep,
                 cnrtMemcpyHostToDev));
  return true;
}

void WavefrontLSTM::Solve()
{
  const int max_wave_size = std::min(kCellNumber, kLstmTimestep);
  const int max_wave_number = kCellNumber + kLstmTimestep - 1;

  for (int wave_idx = 1; wave_idx <= max_wave_number; ++wave_idx)
  {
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

bool WavefrontLSTM::Fetch(absl::Span<float> output)
{
  if (output.size() != sizeof(CellState) * kLstmTimestep / sizeof(float))
  {
    return false;
  }

  CNRT_CHECK(cnrtQueueSync(NULL));
  CNRT_CHECK(cnrtMemcpy((void *)output.data(), (void *)d_output_,
                        sizeof(CellState) * kLstmTimestep,
                        cnrtMemcpyDevToHost));
  return true;
}

void WavefrontLSTM::Finalize()
{
  CNRT_CHECK(cnrtFree((void *)d_model_params_));
  CNRT_CHECK(cnrtFree((void *)d_cell_params_));
  wave_.Finalize();
}
