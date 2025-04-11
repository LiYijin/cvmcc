#include <iostream>
#include <stdio.h>
#include <fstream>

#include "cnrt.h"
#include "../common.h"

unsigned checkResult(const float *result, const float *expect, int size) {
    unsigned int err_cnt = 0;
    for (int i = 0; i < size; i++) {
        if (abs(result[i] - expect[i]) / expect[i] > 0.001) {
            err_cnt++;
        }
    }
    printf("check result over!\n");
    return err_cnt;
}

char *readBinFile(const char *file_name, uint32_t *fileSize) {
    std::filebuf *pbuf;
    std::ifstream filestr;
    size_t size;
    filestr.open(file_name, std::ios::binary);
    if (!filestr) {
        std::cout << "cannot open file " << file_name << std::endl;
        return NULL;
    }
    pbuf = filestr.rdbuf();
    size = pbuf->pubseekoff(0, std::ios::end, std::ios::in);
    pbuf->pubseekpos(0, std::ios::in);
    char *buffer = new char[size]; //(char *) malloc(size);
    if (NULL == buffer) {
        std::cout << "cannot malloc buffer size " << size << std::endl;
        return NULL;
    }
    pbuf->sgetn(buffer, size);
    *fileSize = size;
    filestr.close();
    return buffer;
}

void ReadFile(void *buffer, const std::string &filePath, size_t bufferSize)
{
    std::ifstream file;
    file.open(filePath, std::ios::binary);
    if (!file.is_open()) {
        printf("Open file failed. path = %s", filePath.c_str());
    }

    std::filebuf *buf = file.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size == 0) {
        printf("file size is 0");
    }
    if (size != bufferSize) {
        printf("file size != buffer size");
    }
    buf->pubseekpos(0, std::ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
}
extern void vecmul(float *output, float *a, float *b);
int main()
{
    CNRT_CHECK(cnrtSetDevice(0));
    cnrtNotifier_t notifier_start, notifier_end;
    CNRT_CHECK(cnrtNotifierCreate(&notifier_start));
    CNRT_CHECK(cnrtNotifierCreate(&notifier_end));
    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));

    const int nums = 512;
    // host memory
    float *expect_output, *output, *in0, *in1;

    float *d_output, *d_in0, *d_in1; // device memory
    
    expect_output = (float *)malloc(nums * sizeof(float));
    output = (float *)malloc(nums * sizeof(float));
    in0 = (float *)malloc(nums * sizeof(float));
    in1 = (float *)malloc(nums * sizeof(float));
    ReadFile((void *)in0, "input0.bin", nums * sizeof(float));
    ReadFile((void *)in1, "input1.bin", nums * sizeof(float));
    ReadFile((void *)expect_output, "expect.bin", nums * sizeof(float));

    // 在GPU上分配内存
    CNRT_CHECK(cnrtMalloc((void **)&d_output, nums * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&d_in0, nums * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&d_in1, nums * sizeof(float)));


    // 将向量和矩阵复制到GPU
    CNRT_CHECK(cnrtMemcpy(d_in0, in0, nums * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(d_in1, in1, nums * sizeof(float), cnrtMemcpyHostToDev));

    // 定义线程块和网格
    int numBlocks = 1;

    cnrtDim3_t dim;
    cnrtFunctionType_t func_type;
    get_policy_function_block(&dim, &func_type);
    dim.x = numBlocks;

    // 调用MLU核函数gemv
    void *args[] = { &d_output, &d_in0, &d_in1 };
    CNRT_CHECK(cnrtPlaceNotifier(notifier_start, queue));
    CNRT_CHECK(cnrtInvokeKernel((void*)&vecmul, dim, func_type, args, 0, queue));
    CNRT_CHECK(cnrtPlaceNotifier(notifier_end, queue));
    CNRT_CHECK(cnrtQueueSync(queue));

    float latency = 0.0;
    CNRT_CHECK(cnrtNotifierDuration(notifier_start, notifier_end, &latency));
    
    // 将结果向量从GPU复制回主机内存
    CNRT_CHECK(cnrtMemcpy(output, d_output, nums * sizeof(float), cnrtMemcpyDevToHost));

    printf("[MLU Hardware Time ]: %.3f ms\n", latency / 1000);

    unsigned output_wrong_cnt = checkResult(output, expect_output, nums);
    if (output_wrong_cnt == 0) {
        printf("PASS!\n");
    } else {
        printf("FAIL!\n");
    }
    printf("output wrong cnt = %u / %d\n", output_wrong_cnt, nums);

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


    // 释放在GPU上分配的内存
    CNRT_CHECK(cnrtFree(d_output));
    CNRT_CHECK(cnrtFree(d_in0));
    CNRT_CHECK(cnrtFree(d_in1));
    CNRT_CHECK(cnrtQueueDestroy(queue));

    // 释放在主机上分配的内存
    free(expect_output);
    free(output);
    free(in0);
    free(in1);

    return 0;
}
