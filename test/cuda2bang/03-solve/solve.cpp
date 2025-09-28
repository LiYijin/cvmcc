#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

#include <cnrt.h>

#define HIDDEN_SIZE 256

#define THRESHOLD 1E-2

void solve(float*, float*, float*, float*, float*, float*, float*,
           float*, float*, float*, float*, float*, float*, float*);

unsigned checkResult(const float *result, const float *expect, int size) {
    unsigned int err_cnt = 0;
    for (int i = 0; i < size; i++) {
        if (std::abs(result[i] - expect[i]) / expect[i] > THRESHOLD) {
            err_cnt++;
        }
    }
    return err_cnt;
}

int ReadFile(const std::string &filePath, void *buffer, size_t bufferSize) {
    std::ifstream file;
    file.open(filePath, std::ios::binary);
    if (!file.is_open()) {
        std::cout << "Open file failed. Path = " << filePath << std::endl;
        return 1;
    }

    std::filebuf *buf = file.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size != bufferSize) {
        std::cout << "File size not equal to buffer size. File size = " << size
                  << ", buffer size = " << bufferSize << std::endl;
        return 1;
    }
    buf->pubseekpos(0, std::ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
    return 0;
}

int main(int argc, const char** argv) {
    CNRT_CHECK(cnrtSetDevice(0));
    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));

    // host memory
    float *output, *state_c;
    float *expect_output, *expect_state_c;

    // device memory
    float *d_output, *d_state_c,
        *d_gemvw_0, *d_gemvw_1, *d_gemvw_2, *d_gemvw_3,
        *d_gemvu_0, *d_gemvu_1, *d_gemvu_2, *d_gemvu_3,
        *d_bias_0, *d_bias_1, *d_bias_2, *d_bias_3;

    // read input
    float *whole_input = new float[14 * HIDDEN_SIZE];
    if (ReadFile("input.bin", whole_input, 14 * HIDDEN_SIZE * sizeof(float))) {
        std::cout << "Read whole_input failed" << std::endl;
        return -1;
    }

    // read expect
    float *whole_expect = new float[2 * HIDDEN_SIZE];
    if (ReadFile("expect.bin", whole_expect, 2 * HIDDEN_SIZE * sizeof(float))) {
        printf("Read expect failed");
        return -1;
    }

    // host memory 分配数据
    output = whole_input;
    state_c = whole_input + HIDDEN_SIZE;

    expect_output = whole_expect;
    expect_state_c = whole_expect + HIDDEN_SIZE;

    // device memory allocation
    float *d_whole_input;
    CNRT_CHECK(cnrtMalloc((void **)&d_whole_input, 14 * HIDDEN_SIZE * sizeof(float)));

    // device memory 分配数据
    d_output = d_whole_input;
    d_state_c = d_whole_input + HIDDEN_SIZE;
    d_gemvw_0 = d_whole_input + 2 * HIDDEN_SIZE;
    d_gemvw_1 = d_whole_input + 3 * HIDDEN_SIZE;
    d_gemvw_2 = d_whole_input + 4 * HIDDEN_SIZE;
    d_gemvw_3 = d_whole_input + 5 * HIDDEN_SIZE;
    d_gemvu_0 = d_whole_input + 6 * HIDDEN_SIZE;
    d_gemvu_1 = d_whole_input + 7 * HIDDEN_SIZE;
    d_gemvu_2 = d_whole_input + 8 * HIDDEN_SIZE;
    d_gemvu_3 = d_whole_input + 9 * HIDDEN_SIZE;
    d_bias_0 = d_whole_input + 10 * HIDDEN_SIZE;
    d_bias_1 = d_whole_input + 11 * HIDDEN_SIZE;
    d_bias_2 = d_whole_input + 12 * HIDDEN_SIZE;
    d_bias_3 = d_whole_input + 13 * HIDDEN_SIZE;

    // copy data to device
    CNRT_CHECK(cnrtMemcpy(d_whole_input, whole_input, 14 * HIDDEN_SIZE * sizeof(float), cnrtMemcpyHostToDev));

    void *args[] = { &d_output, &d_state_c,
        &d_gemvw_0, &d_gemvw_1, &d_gemvw_2, &d_gemvw_3,
        &d_gemvu_0, &d_gemvu_1, &d_gemvu_2, &d_gemvu_3,
        &d_bias_0, &d_bias_1, &d_bias_2, &d_bias_3 };

    uint32_t blockDim = 1;

    cnrtDim3_t dim = {blockDim, 1, 1};
    cnrtFunctionType_t func_type = cnrtFuncTypeBlock;

    // Note: The solve kernel cannot warmup! It can only execute once! Because the state_c is readed and writed in the kernel.

    CNRT_CHECK(cnrtInvokeKernel((void*)&solve, dim, func_type, args, 0, queue));

    CNRT_CHECK(cnrtQueueSync(queue));

    CNRT_CHECK(cnrtMemcpy(output, d_output, sizeof(float) * HIDDEN_SIZE, cnrtMemcpyDevToHost));
    CNRT_CHECK(cnrtMemcpy(state_c, d_state_c, sizeof(float) * HIDDEN_SIZE, cnrtMemcpyDevToHost));

    int ret = 0;
    unsigned output_err_cnt = checkResult(output, expect_output, HIDDEN_SIZE);
    unsigned state_c_err_cnt = checkResult(state_c, expect_state_c, HIDDEN_SIZE);
    if (output_err_cnt == 0 && state_c_err_cnt == 0) {
        std::cout << "PASS!" << std::endl;
    } else {
        std::cout << "FAIL!" << std::endl;
        ret = 1;
    }

    std::cout << "output wrong count: " << output_err_cnt << " / " << HIDDEN_SIZE << std::endl;
    std::cout << "output: " << output[0] << " " << output[1] << std::endl;
    std::cout << "expect_output: " << expect_output[0] << " " << expect_output[1] << std::endl;

    std::cout << "state_c wrong count: " << state_c_err_cnt << " / " << HIDDEN_SIZE << std::endl;
    std::cout << "state_c: " << state_c[0] << " " << state_c[1] << std::endl;
    std::cout << "expect_state_c: " << expect_state_c[0] << " " << expect_state_c[1] << std::endl;

    CNRT_CHECK(cnrtFree(d_whole_input));

    CNRT_CHECK(cnrtQueueDestroy(queue));

    delete[] whole_input;
    delete[] whole_expect;

    return ret;
}
