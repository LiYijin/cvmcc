#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <fstream>

#include <cnrt.h>

void gemv(float *d_input, float *d_temp, float *weights);

unsigned checkResult(const float *result, const float *expect, int size) {
    unsigned int err_cnt = 0;
    for (int i = 0; i < size; i++) {
        if (fabs(result[i] - expect[i]) / expect[i] > 0.001) {
            err_cnt++;
        }
    }
    return err_cnt;
}

void ReadFile(void *buffer, const std::string &filePath, size_t bufferSize) {
    std::ifstream file;
    file.open(filePath, std::ios::binary);
    if (!file.is_open()) {
        printf("Open file failed. path = %s", filePath.c_str());
    }

    std::filebuf *buf = file.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size != bufferSize) {
        printf("file size != buffer size");
    }
    buf->pubseekpos(0, std::ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
}

int main() {
    CNRT_CHECK(cnrtSetDevice(0));
    cnrtNotifier_t notifier_start, notifier_end;
    CNRT_CHECK(cnrtNotifierCreate(&notifier_start));
    CNRT_CHECK(cnrtNotifierCreate(&notifier_end));
    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));

    const int rows = 256;
    const int cols = 256;
    // host memory
    float *expect_output, *output, *vector, *matrix;
    // device memory
    float *d_output, *d_vector, *d_matrix;

    expect_output = (float *)malloc(cols * sizeof(float));
    output = (float *)malloc(cols * sizeof(float));
    vector = (float *)malloc(rows * sizeof(float));
    matrix = (float *)malloc(rows * cols * sizeof(float));

    ReadFile(vector, "input_0_vector.bin", rows * sizeof(float));
    ReadFile(matrix, "input_1_matrix.bin", rows * cols * sizeof(float));
    ReadFile(expect_output, "expect.bin", cols * sizeof(float));

    // 在MLU上分配内存
    CNRT_CHECK(cnrtMalloc((void **)&d_output, cols * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&d_vector, rows * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&d_matrix, rows * cols * sizeof(float)));

    // 将向量和矩阵复制到MLU
    CNRT_CHECK(cnrtMemcpy(d_vector, vector, rows * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(d_matrix, matrix, rows * cols * sizeof(float), cnrtMemcpyHostToDev));

    // 定义线程块和网格
    unsigned numBlocks = 1;

    cnrtDim3_t dim = {numBlocks, 1, 1};
    cnrtFunctionType_t func_type = cnrtFuncTypeBlock;

    // 调用MLU核函数gemv
    void *args[] = { &d_vector, &d_output, &d_matrix };
    CNRT_CHECK(cnrtPlaceNotifier(notifier_start, queue));
    CNRT_CHECK(cnrtInvokeKernel((void*)&gemv, dim, func_type, args, 0, queue));
    CNRT_CHECK(cnrtPlaceNotifier(notifier_end, queue));
    CNRT_CHECK(cnrtQueueSync(queue));

    float latency = 0.0;
    CNRT_CHECK(cnrtNotifierDuration(notifier_start, notifier_end, &latency));

    // 将结果向量从MLU复制回主机内存
    CNRT_CHECK(cnrtMemcpy(output, d_output, cols * sizeof(float), cnrtMemcpyDevToHost));

    printf("[MLU Hardware Time ]: %.3f ms\n", latency / 1000);

    int ret = 0;
    unsigned output_wrong_cnt = checkResult(output, expect_output, cols);
    if (output_wrong_cnt == 0) {
        printf("PASS!\n");
    } else {
        printf("FAIL!\n");
        ret = 1;
    }
    printf("output wrong cnt = %u / %d\n", output_wrong_cnt, cols);

    // 打印结果向量的前10个元素
    printf("Result output vector: ");
    for (int i = 0; i < 10; i++) {
        printf("%f ", output[i]);
    }
    printf("\n");

    printf("Expect output vector: ");
    for (int i = 0; i < 10; i++) {
        printf("%f ", expect_output[i]);
    }
    printf("\n");

    // 释放在MLU上分配的内存
    CNRT_CHECK(cnrtFree(d_output));
    CNRT_CHECK(cnrtFree(d_vector));
    CNRT_CHECK(cnrtFree(d_matrix));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_start));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_end));
    CNRT_CHECK(cnrtQueueDestroy(queue));

    // 释放在主机上分配的内存
    free(expect_output);
    free(output);
    free(vector);
    free(matrix);

    return ret;
}
