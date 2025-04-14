#include <fstream>
#include <iostream>
#include <chrono>

#include "resnet.h"

namespace
{
    std::vector<d_type> ReadFloatFromBinaryFile(const std::string &path)
    {
        std::ifstream in_file(path, std::ios::binary);
        if (!in_file.good())
        {
            fprintf(stderr, "Can't open file : %s\n", path.c_str());
        }
        in_file.seekg(0, std::ios::end);
        int count = in_file.tellg() / sizeof(d_type);
        std::vector<d_type> buf(count);
        in_file.seekg(0, std::ios::beg);
        in_file.read((char *)buf.data(), count * sizeof(d_type));
        return buf;
    }
} // namespace

int main(int argc, const char *argv[])
{
    std::vector<d_type> input = ReadFloatFromBinaryFile("../../data/resnet_input_params.bin");
    std::vector<d_type> model = ReadFloatFromBinaryFile("../../data/resnet_model_params.bin");
    std::vector<d_type> expect_result = ReadFloatFromBinaryFile("../../data/expect_result.bin");

    std::vector<d_type> model_params(model.size());
    std::vector<d_type> input_params(input.size());

    std::copy(model.cbegin(), model.cend(), model_params.begin());
    std::copy(input.cbegin(), input.cend(), input_params.begin());

    std::vector<d_type> output(1000);

    printf("%f %f\n", model_params[0], input_params[0]);
    auto network = new resnet::ResNet(1, 1, model_params);
    network->Initialize(input_params);

    int warmup = 0;
    int repeat = 1;

    for (int i = 0; i < warmup; i++)
    {
        network->Solve();
    }
    cnrtQueueSync(nullptr);

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < repeat; i++)
    {
        network->Solve();
    }
    cnrtQueueSync(nullptr);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> latency = end - start;
    std::cout << "Average time: " << latency.count() / repeat << " ms" << std::endl;

    network->Fetch(output);
    network->Finalize();

    float ret = 0.;
    for (int i = 0; i < 1000; i++)
    {
        float absolute_error = fabs((float)output.data()[i] - (float)expect_result[i]);
        if (absolute_error > 0.003)
        {
            std::cout << "Diff at index [" << i << "], should be " << expect_result[i] << ", but get " << output.data()[i] << std::endl;
        }

        ret += absolute_error;
    }

    std::cout << "[MLU Avg Ret]: " << ret / 1000 << std::endl;
    return 0;
}