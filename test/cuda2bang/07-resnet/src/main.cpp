#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

#include "resnet.h"
#include <cnrt.h>

namespace {
std::vector<d_type> ReadFloatFromBinaryFile(const std::string &path) {
  std::ifstream in_file(path, std::ios::binary);
  if (!in_file.good()) {
    throw std::runtime_error("Failed to open file: " + path);
  }
  in_file.seekg(0, std::ios::end);
  int count = in_file.tellg() / sizeof(d_type);
  std::vector<d_type> buf(count);
  in_file.seekg(0, std::ios::beg);
  in_file.read((char *)buf.data(), count * sizeof(d_type));
  return buf;
}
} // namespace

int main(int argc, const char *argv[]) {
  std::vector<d_type> model =
      ReadFloatFromBinaryFile("data/resnet_model_params.bin");
  std::vector<d_type> input =
      ReadFloatFromBinaryFile("data/resnet_input_params.bin");
  std::vector<d_type> expect_result =
      ReadFloatFromBinaryFile("data/expect_result.bin");
  std::vector<d_type> output(expect_result);

  auto network = new resnet::ResNet(1, 1, model.data());

  network->Initialize(input.data());
  network->Solve();
  network->Fetch(output.data());

  double diff = 0;
  for (int j = 0; j < output.size(); ++j) {
    diff += std::abs(output[j] - expect_result[j]);
  }
  double avg_diff = diff / output.size();
  std::cout << "Average diff: " << avg_diff << std::endl;
  if (!(avg_diff < 1e-2)) {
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
  std::cout << "Average time: " << latency.count() / repeat << " ms" << std::endl;
  network->Finalize();
  delete network;
  return 0;
}