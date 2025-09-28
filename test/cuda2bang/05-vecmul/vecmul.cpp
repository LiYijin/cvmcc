#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <cnrt.h>

unsigned checkResult(const float *result, const float *expect, int size) {
    unsigned int err_cnt = 0;
    for (int i = 0; i < size; i++) {
        if (fabs(result[i] - expect[i]) / expect[i] > 0.001) {
            err_cnt++;
        }
    }
    return err_cnt;
}

extern void vecmul(float *output, float *a, float *b);

int main() {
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

    for (int i = 0; i < nums; i++) {
        in0[i] = (rand() / (float)RAND_MAX) * 1024;
        in1[i] = (rand() / (float)RAND_MAX) * 1024;
        expect_output[i] = in0[i] * in1[i];
    }

    // 在MLU上分配内存
    CNRT_CHECK(cnrtMalloc((void **)&d_output, nums * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&d_in0, nums * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&d_in1, nums * sizeof(float)));

    // 将向量复制到MLU
    CNRT_CHECK(cnrtMemcpy(d_in0, in0, nums * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(d_in1, in1, nums * sizeof(float), cnrtMemcpyHostToDev));

    // 定义线程块和网格
    unsigned numBlocks = 1;

    cnrtDim3_t dim = {numBlocks, 1, 1};
    cnrtFunctionType_t func_type = cnrtFuncTypeBlock;

    // 调用MLU核函数vecmul
    void *args[] = { &d_output, &d_in0, &d_in1 };
    CNRT_CHECK(cnrtPlaceNotifier(notifier_start, queue));
    CNRT_CHECK(cnrtInvokeKernel((void*)&vecmul, dim, func_type, args, 0, queue));
    CNRT_CHECK(cnrtPlaceNotifier(notifier_end, queue));
    CNRT_CHECK(cnrtQueueSync(queue));

    float latency = 0.0;
    CNRT_CHECK(cnrtNotifierDuration(notifier_start, notifier_end, &latency));

    // 将结果向量从MLU复制回主机内存
    CNRT_CHECK(cnrtMemcpy(output, d_output, nums * sizeof(float), cnrtMemcpyDevToHost));

    printf("[MLU Hardware Time ]: %.3f ms\n", latency / 1000);

    int ret = 0;
    unsigned output_wrong_cnt = checkResult(output, expect_output, nums);
    if (output_wrong_cnt == 0) {
        printf("PASS!\n");
    } else {
        printf("FAIL!\n");
        ret = 1;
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


    // 释放在MLU上分配的内存
    CNRT_CHECK(cnrtFree(d_output));
    CNRT_CHECK(cnrtFree(d_in0));
    CNRT_CHECK(cnrtFree(d_in1));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_start));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_end));
    CNRT_CHECK(cnrtQueueDestroy(queue));

    // 释放在主机上分配的内存
    free(expect_output);
    free(output);
    free(in0);
    free(in1);

    return ret;
}
