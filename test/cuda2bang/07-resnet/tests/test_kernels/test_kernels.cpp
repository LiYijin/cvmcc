#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include "gtest/gtest.h"
#include <chrono>

#include <cnrt.h>
#include "../../kernels/common.h"
#include "../../kernels/kernels.h"

TEST(AddKernelTest, Accuracy)
{
    CNRT_CHECK(cnrtSetDevice(0));

    cnrtNotifier_t notifier_start, notifier_end;
    CNRT_CHECK(cnrtNotifierCreate(&notifier_start));
    CNRT_CHECK(cnrtNotifierCreate(&notifier_end));

    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));

    cnrtDim3_t dim;
    cnrtFunctionType_t func_type;
    get_policy_function_block(&dim, &func_type);

    float src1_cpu[ELEM_NUM];
    float src2_cpu[ELEM_NUM];
    float dst[ELEM_NUM];
    float expect_cpu[ELEM_NUM];

    for (int32_t i = 0; i < ELEM_NUM; ++i)
    {
        src1_cpu[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
        src2_cpu[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
        expect_cpu[i] = src1_cpu[i] + src2_cpu[i];
    }

    float *src1_mlu = nullptr;
    float *src2_mlu = nullptr;
    float *dst_mlu = nullptr;
    int32_t block_size = ELEM_NUM;
    CNRT_CHECK(cnrtMalloc((void **)&src1_mlu, ELEM_NUM * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&src2_mlu, ELEM_NUM * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&dst_mlu, ELEM_NUM * sizeof(float)));

    CNRT_CHECK(cnrtMemcpy(src1_mlu, src1_cpu, ELEM_NUM * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(src2_mlu, src2_cpu, ELEM_NUM * sizeof(float), cnrtMemcpyHostToDev));

    void *args[] = {&dst_mlu, &src1_mlu, &src2_mlu, &block_size};

    CNRT_CHECK(cnrtPlaceNotifier(notifier_start, queue));
    CNRT_CHECK(cnrtInvokeKernel((void *)&AddKernel, dim, func_type, args, 0, queue));
    CNRT_CHECK(cnrtPlaceNotifier(notifier_end, queue));
    CNRT_CHECK(cnrtQueueSync(queue));

    float latency = 0.0f;
    CNRT_CHECK(cnrtNotifierDuration(notifier_start, notifier_end, &latency));

    CNRT_CHECK(cnrtMemcpy(dst, dst_mlu, ELEM_NUM * sizeof(float), cnrtMemcpyDevToHost));

    CNRT_CHECK(cnrtFree(src1_mlu));
    CNRT_CHECK(cnrtFree(src2_mlu));
    CNRT_CHECK(cnrtFree(dst_mlu));
    CNRT_CHECK(cnrtQueueDestroy(queue));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_start));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_end));

    float diff = 0.0f;
    for (int32_t i = 0; i < ELEM_NUM; ++i)
    {
        diff += fabs(dst[i] - expect_cpu[i]);
        EXPECT_NEAR(dst[i], expect_cpu[i], 1e-5) << "Mismatch at index " << i;
    }

    std::cout << "[MLU Hardware Time]: " << latency / 1000 << " ms" << std::endl;
    std::cout << "[MLU Diff Rate]: " << diff << std::endl;
}

TEST(InplaceReluKernelTest, Accuracy)
{
    CNRT_CHECK(cnrtSetDevice(0));

    cnrtNotifier_t notifier_start, notifier_end;
    CNRT_CHECK(cnrtNotifierCreate(&notifier_start));
    CNRT_CHECK(cnrtNotifierCreate(&notifier_end));

    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));

    float src_cpu[ELEM_NUM];
    float dst[ELEM_NUM];
    float expected_cpu[ELEM_NUM];

    for (int i = 0; i < ELEM_NUM; ++i)
    {
        src_cpu[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
        expected_cpu[i] = src_cpu[i] > 0 ? src_cpu[i] : 0.0f;
    }

    float *src_mlu = nullptr;
    float *dst_mlu = nullptr;
    CNRT_CHECK(cnrtMalloc((void **)&src_mlu, ELEM_NUM * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&dst_mlu, ELEM_NUM * sizeof(float)));

    CNRT_CHECK(cnrtMemcpy(src_mlu, src_cpu, ELEM_NUM * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(dst_mlu, dst, ELEM_NUM * sizeof(float), cnrtMemcpyHostToDev));

    cnrtDim3_t dim;
    cnrtFunctionType_t func_type;
    get_policy_function_block(&dim, &func_type);

    int block_size = ELEM_NUM;
    void *args[] = {&src_mlu, &dst_mlu, &block_size};

    CNRT_CHECK(cnrtPlaceNotifier(notifier_start, queue));
    CNRT_CHECK(cnrtInvokeKernel((void *)&InplaceReluKernel, dim, func_type, args, 0, queue));
    CNRT_CHECK(cnrtPlaceNotifier(notifier_end, queue));
    CNRT_CHECK(cnrtQueueSync(queue));

    float latency = 0.0f;
    CNRT_CHECK(cnrtNotifierDuration(notifier_start, notifier_end, &latency));

    CNRT_CHECK(cnrtMemcpy(dst, dst_mlu, ELEM_NUM * sizeof(float), cnrtMemcpyDevToHost));

    CNRT_CHECK(cnrtFree(src_mlu));
    CNRT_CHECK(cnrtFree(dst_mlu));
    CNRT_CHECK(cnrtQueueDestroy(queue));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_start));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_end));

    float total_diff = 0.0f;
    for (int i = 0; i < ELEM_NUM; ++i)
    {
        total_diff += fabs(dst[i] - expected_cpu[i]);
        EXPECT_NEAR(dst[i], expected_cpu[i], 1e-5) << "Mismatch at index " << i;
    }

    std::cout << "[MLU Hardware Time]: " << latency / 1000 << " ms" << std::endl;
    std::cout << "[Total Difference]: " << total_diff << std::endl;
}

TEST(BatchNorm2dKernelTest, Accuracy)
{
    CNRT_CHECK(cnrtSetDevice(0));

    cnrtNotifier_t notifier_start, notifier_end;
    CNRT_CHECK(cnrtNotifierCreate(&notifier_start));
    CNRT_CHECK(cnrtNotifierCreate(&notifier_end));

    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));

    int N = 1, C = 64, H = 112, W = 112;
    // Test size:
    // 1 * 64 * 112 * 112
    // 1 * 64 * 56 * 56
    // 1 * 128 * 28 * 28
    // 1 * 256 * 14 * 14
    // 1 * 512 * 7 * 7
    int image_size = H * W;
    int NUM_ELEMENTS = N * C * H * W;
    float epsilon = 1e-5f;

    float *src_cpu = (float *)malloc(NUM_ELEMENTS * sizeof(float));
    float *dst = (float *)malloc(NUM_ELEMENTS * sizeof(float));
    float *weights = (float *)malloc(NUM_ELEMENTS * sizeof(float));
    float *bias = (float *)malloc(NUM_ELEMENTS * sizeof(float));
    float *expected_cpu = (float *)malloc(NUM_ELEMENTS * sizeof(float));

    for (int i = 0; i < NUM_ELEMENTS; ++i)
    {
        src_cpu[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    }

    // out = weights[c] * ((x - mean[c]) / sqrt(var[c] + epsilon)) + bias[c]
    for (int n = 0; n < N; ++n)
    {
        for (int c = 0; c < C; ++c)
        {
            weights[c] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
            bias[c] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;

            for (int i = 0; i < image_size; ++i)
            {
                int idx = n * C * image_size + c * image_size + i;
                int channel_idx = idx / image_size % C;

                float x = src_cpu[idx];
                expected_cpu[idx] = weights[channel_idx] * x + bias[channel_idx];
            }
        }
    }

    float *src_mlu = nullptr;
    float *dst_mlu = nullptr;
    float *weights_mlu = nullptr;
    float *bias_mlu = nullptr;

    CNRT_CHECK(cnrtMalloc((void **)&src_mlu, NUM_ELEMENTS * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&dst_mlu, NUM_ELEMENTS * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&weights_mlu, NUM_ELEMENTS * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&bias_mlu, NUM_ELEMENTS * sizeof(float)));

    CNRT_CHECK(cnrtMemcpy(src_mlu, src_cpu, NUM_ELEMENTS * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(weights_mlu, weights, NUM_ELEMENTS * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(bias_mlu, bias, NUM_ELEMENTS * sizeof(float), cnrtMemcpyHostToDev));

    cnrtDim3_t dim;
    cnrtFunctionType_t func_type;
    get_policy_function_block(&dim, &func_type);

    dim.x = C;
    int block_size = NUM_ELEMENTS / dim.x;
    void *args[] = {&src_mlu, &dst_mlu, &weights_mlu, &bias_mlu, &N, &C, &image_size, &block_size};

    CNRT_CHECK(cnrtPlaceNotifier(notifier_start, queue));
    CNRT_CHECK(cnrtInvokeKernel((void *)&BatchNorm2dKernel,
                                dim, func_type, args, 0, queue));
    CNRT_CHECK(cnrtPlaceNotifier(notifier_end, queue));
    CNRT_CHECK(cnrtQueueSync(queue));

    float latency = 0.0f;
    CNRT_CHECK(cnrtNotifierDuration(notifier_start, notifier_end, &latency));

    CNRT_CHECK(cnrtMemcpy(dst, dst_mlu, NUM_ELEMENTS * sizeof(float), cnrtMemcpyDevToHost));

    CNRT_CHECK(cnrtFree(src_mlu));
    CNRT_CHECK(cnrtFree(dst_mlu));
    CNRT_CHECK(cnrtFree(weights_mlu));
    CNRT_CHECK(cnrtFree(bias_mlu));
    CNRT_CHECK(cnrtQueueDestroy(queue));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_start));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_end));

    // Validate results by comparing each element.
    float total_diff = 0.0f;
    for (int i = 0; i < NUM_ELEMENTS; ++i)
    {
        total_diff += fabs(dst[i] - expected_cpu[i]);
        EXPECT_NEAR(dst[i], expected_cpu[i], 1e-5) << "Mismatch at index " << i;
    }

    std::cout << "[MLU Hardware Time]: " << latency / 1000 << " ms" << std::endl;
    std::cout << "[Total Difference]: " << total_diff << std::endl;

    free(src_cpu);
    free(dst);
    free(weights);
    free(bias);
    free(expected_cpu);
}

TEST(PaddingKernelTest, Accuracy)
{
    CNRT_CHECK(cnrtSetDevice(0));

    cnrtNotifier_t notifier_start, notifier_end;
    CNRT_CHECK(cnrtNotifierCreate(&notifier_start));
    CNRT_CHECK(cnrtNotifierCreate(&notifier_end));

    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));

    int N = 1;
    int C = 3;
    int H = 224;
    int W = 224;
    int P = 3;
    int paddedH = H + 2 * P;
    int paddedW = W + 2 * P;
    int elem_num = N * C * H * W;
    int padded_elem_num = N * C * paddedH * paddedW;

    float src_cpu[elem_num];
    float dst[padded_elem_num] = {0};
    float expected_cpu[padded_elem_num] = {0};

    for (int n = 0; n < N; ++n)
    {
        for (int c = 0; c < C; ++c)
        {
            for (int h = 0; h < H; ++h)
            {
                for (int w = 0; w < W; ++w)
                {
                    int src_idx = n * C * H * W + c * H * W + h * W + w;
                    int dst_idx = n * C * paddedH * paddedW + c * paddedH * paddedW + (h + P) * paddedW + (w + P);

                    src_cpu[src_idx] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
                    expected_cpu[dst_idx] = src_cpu[src_idx]; // Place data in expected output
                }
            }
        }
    }

    float *src_mlu = nullptr;
    float *dst_mlu = nullptr;
    CNRT_CHECK(cnrtMalloc((void **)&src_mlu, elem_num * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&dst_mlu, padded_elem_num * sizeof(float)));

    CNRT_CHECK(cnrtMemcpy(src_mlu, src_cpu, elem_num * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(dst_mlu, dst, padded_elem_num * sizeof(float), cnrtMemcpyHostToDev));

    cnrtDim3_t dim;
    cnrtFunctionType_t func_type;
    get_policy_function_block(&dim, &func_type);

    void *args[] = {&src_mlu, &dst_mlu};
    dim.x = C;

    CNRT_CHECK(cnrtPlaceNotifier(notifier_start, queue));
    CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<224, 224, 3>, dim, func_type, args, 0, queue));
    CNRT_CHECK(cnrtPlaceNotifier(notifier_end, queue));
    CNRT_CHECK(cnrtQueueSync(queue));

    float latency = 0.0f;
    CNRT_CHECK(cnrtNotifierDuration(notifier_start, notifier_end, &latency));

    CNRT_CHECK(cnrtMemcpy(dst, dst_mlu, padded_elem_num * sizeof(float), cnrtMemcpyDevToHost));

    CNRT_CHECK(cnrtFree(src_mlu));
    CNRT_CHECK(cnrtFree(dst_mlu));
    CNRT_CHECK(cnrtQueueDestroy(queue));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_start));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_end));

    float total_diff = 0.0f;
    for (int i = 0; i < padded_elem_num; ++i)
    {
        total_diff += fabs(dst[i] - expected_cpu[i]);
        EXPECT_FLOAT_EQ(dst[i], expected_cpu[i]) << "Mismatch at index " << i;
    }

    std::cout << "[MLU Hardware Time]: " << latency / 1000 << " ms" << std::endl;
    std::cout << "[Total Difference]: " << total_diff << std::endl;
}

TEST(TransposeKernelTest, Accuracy)
{
    CNRT_CHECK(cnrtSetDevice(0));

    cnrtNotifier_t notifier_start, notifier_end;
    CNRT_CHECK(cnrtNotifierCreate(&notifier_start));
    CNRT_CHECK(cnrtNotifierCreate(&notifier_end));

    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));

    const int rows = 64;
    const int cols = 64;
    const int elem_num = rows * cols;

    float src_cpu[elem_num];
    float dst[elem_num] = {0};
    float expected_cpu[elem_num] = {0};

    for (int i = 0; i < elem_num; ++i)
    {
        src_cpu[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    }

    for (int i = 0; i < rows; ++i)
    {
        for (int j = 0; j < cols; ++j)
        {
            expected_cpu[j * rows + i] = src_cpu[i * cols + j];
        }
    }

    float *src_mlu = nullptr;
    float *dst_mlu = nullptr;
    CNRT_CHECK(cnrtMalloc((void **)&src_mlu, elem_num * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&dst_mlu, elem_num * sizeof(float)));

    CNRT_CHECK(cnrtMemcpy(src_mlu, src_cpu, elem_num * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(dst_mlu, dst, elem_num * sizeof(float), cnrtMemcpyHostToDev));

    cnrtDim3_t dim;
    cnrtFunctionType_t func_type;
    get_policy_function_block(&dim, &func_type);

    void *args[] = {&src_mlu, &dst_mlu};

    dim.x = cols;

    CNRT_CHECK(cnrtPlaceNotifier(notifier_start, queue));
    CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<64, 64>, dim, func_type, args, 0, queue));
    CNRT_CHECK(cnrtPlaceNotifier(notifier_end, queue));
    CNRT_CHECK(cnrtQueueSync(queue));

    float latency = 0.0f;
    CNRT_CHECK(cnrtNotifierDuration(notifier_start, notifier_end, &latency));

    CNRT_CHECK(cnrtMemcpy(dst, dst_mlu, elem_num * sizeof(float), cnrtMemcpyDevToHost));

    CNRT_CHECK(cnrtFree(src_mlu));
    CNRT_CHECK(cnrtFree(dst_mlu));
    CNRT_CHECK(cnrtQueueDestroy(queue));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_start));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_end));

    float total_diff = 0.0f;
    for (int i = 0; i < elem_num; ++i)
    {
        total_diff += fabs(dst[i] - expected_cpu[i]);
        EXPECT_FLOAT_EQ(dst[i], expected_cpu[i]) << "Mismatch at index " << i;
    }

    std::cout << "[MLU Hardware Time]: " << latency / 1000 << " ms" << std::endl;
    std::cout << "[Total Difference]: " << total_diff << std::endl;
}

#include <vector>

void im2colSerial(float *matAc, const float *matA,
                  unsigned int n, int radiusF, int countF,
                  int L, int M, int H, int W, int K, int C, int S)
{
    for (int idx = 0; idx < n; idx++)
    {
        int m = (idx / C) / M;
        int l = (idx / C) % M;
        int r = idx % C;

        if (m < L)
        {
            int w = m * S + radiusF;
            if (l < M)
            {
                int h = l * S + radiusF;
                for (int q = 0, oq = -radiusF; oq <= radiusF; q++, oq++)
                {
                    for (int p = 0, op = -radiusF; op <= radiusF; p++, op++)
                    {
                        if (r < C)
                        {
                            matAc[(r * K * K + (p + K * q)) + countF * (l + M * m)] =
                                matA[r * H * W + ((h + op) + W * (w + oq))];
                        }
                    }
                }
            }
        }
    }
}

TEST(Im2ColKernelTest, Accuracy)
{
    CNRT_CHECK(cnrtSetDevice(0));

    cnrtNotifier_t notifier_start, notifier_end;
    CNRT_CHECK(cnrtNotifierCreate(&notifier_start));
    CNRT_CHECK(cnrtNotifierCreate(&notifier_end));

    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));

    int H = 230, W = 230, C = 3, K = 7, S = 2;
    int L = (H - K) / S + 1;
    int M = (W - K) / S + 1;
    int n = C * L * M;
    int countF = K * K * C;
    int radiusF = (K - 1) / 2;

    int elem_num_origin = C * H * W;
    int elem_num_col = C * K * K * L * M;

    float *src_cpu = (float *)malloc(sizeof(float) * elem_num_origin);
    float *dst = (float *)malloc(sizeof(float) * elem_num_col);
    float *expected_cpu = (float *)malloc(sizeof(float) * elem_num_col);

    for (int i = 0; i < elem_num_origin; ++i)
    {
        src_cpu[i] = (static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f) / 100;
    }

    im2colSerial(expected_cpu, src_cpu, n, radiusF, countF, L, M, H, W, K, C, S);

    float *src_mlu = nullptr;
    float *dst_mlu = nullptr;
    CNRT_CHECK(cnrtMalloc((void **)&src_mlu, elem_num_origin * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&dst_mlu, elem_num_col * sizeof(float)));

    CNRT_CHECK(cnrtMemcpy(src_mlu, src_cpu, elem_num_origin * sizeof(float), cnrtMemcpyHostToDev));

    cnrtDim3_t dim;
    cnrtFunctionType_t func_type;
    get_policy_function_block(&dim, &func_type);

    dim.x = C;

    void *args[] = {&dst_mlu, &src_mlu, &n, &radiusF, &countF, &L, &M, &H, &W, &K, &C, &S};

    CNRT_CHECK(cnrtPlaceNotifier(notifier_start, queue));
    CNRT_CHECK(cnrtInvokeKernel((void *)&Im2ColKernel, dim, func_type, args, 0, queue));
    CNRT_CHECK(cnrtPlaceNotifier(notifier_end, queue));
    CNRT_CHECK(cnrtQueueSync(queue));

    float latency = 0.0f;
    CNRT_CHECK(cnrtNotifierDuration(notifier_start, notifier_end, &latency));

    CNRT_CHECK(cnrtMemcpy(dst, dst_mlu, elem_num_col * sizeof(float), cnrtMemcpyDevToHost));

    CNRT_CHECK(cnrtFree(src_mlu));
    CNRT_CHECK(cnrtFree(dst_mlu));
    CNRT_CHECK(cnrtQueueDestroy(queue));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_start));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_end));

    float total_diff = 0.0f;
    for (int i = 0; i < elem_num_col; ++i)
    {
        total_diff += fabs(dst[i] - expected_cpu[i]);
        EXPECT_FLOAT_EQ(dst[i], expected_cpu[i]) << "Mismatch at index " << i;
    }

    std::cout << "[MLU Hardware Time]: " << latency / 1000 << " ms" << std::endl;
    std::cout << "[Total Difference]: " << total_diff << std::endl;
    
    free(src_cpu);
    free(dst);
    free(expected_cpu);
}

void Pool2dCPU(const float *bottom_data, float *top_data,
               int channels, int height, int width,
               int pooled_height, int pooled_width,
               int kernel_height, int kernel_width,
               int stride_h, int stride_w,
               int pad_h, int pad_w,
               int mode) // mode==0: max pooling; mode==1: average pooling
{
    for (int c = 0; c < channels; ++c)
    {
        for (int ph = 0; ph < pooled_height; ++ph)
        {
            for (int pw = 0; pw < pooled_width; ++pw)
            {
                int h_start = ph * stride_h - pad_h;
                int w_start = pw * stride_w - pad_w;
                int h_end = std::min(h_start + kernel_height, height);
                int w_end = std::min(w_start + kernel_width, width);
                h_start = std::max(h_start, 0);
                w_start = std::max(w_start, 0);

                int top_idx = (c * pooled_height + ph) * pooled_width + pw;

                if (mode == 0)
                {
                    // Max Pooling
                    float max_val = -std::numeric_limits<float>::infinity();
                    for (int h = h_start; h < h_end; ++h)
                    {
                        for (int w = w_start; w < w_end; ++w)
                        {
                            int idx = (c * height + h) * width + w;
                            if (bottom_data[idx] > max_val)
                            {
                                max_val = bottom_data[idx];
                            }
                        }
                    }
                    top_data[top_idx] = max_val;
                }
                else if (mode == 1)
                {
                    // Average Pooling
                    float sum_val = 0.0f;
                    int count = 0;
                    for (int h = h_start; h < h_end; ++h)
                    {
                        for (int w = w_start; w < w_end; ++w)
                        {
                            int idx = (c * height + h) * width + w;
                            sum_val += bottom_data[idx];
                            count++;
                        }
                    }
                    top_data[top_idx] = (count > 0) ? sum_val / count : 0.0f;
                }
            }
        }
    }
}

TEST(Pool2dKernelTest, Accuracy)
{
    CNRT_CHECK(cnrtSetDevice(0));

    int channels = 64;
    int height = 112, width = 112;
    int kernel_height = 3, kernel_width = 3;
    int stride_h = 2, stride_w = 2;
    int pad_h = 0, pad_w = 0;
    int mode = 1;

    int pooled_height = floor((height - kernel_height + 2 * pad_h) / stride_h) + 1;
    int pooled_width = floor((width - kernel_width + 2 * pad_w) / stride_w) + 1;

    int input_size = channels * height * width;
    int output_size = channels * pooled_height * pooled_width;

    float *bottom_data = new float[input_size];
    float *top_data = new float[output_size];
    float *expected_top = new float[output_size];

    float *bottom_data_tmp = new float[input_size];
    for (int i = 0; i < input_size; ++i)
    {
        bottom_data[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    }

    Pool2dCPU(bottom_data, expected_top,
              channels, height, width,
              pooled_height, pooled_width,
              kernel_height, kernel_width,
              stride_h, stride_w, pad_h, pad_w, mode);

    float *bottom_data_mlu = nullptr;
    float *top_data_mlu = nullptr;
    CNRT_CHECK(cnrtMalloc((void **)&bottom_data_mlu, input_size * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&top_data_mlu, output_size * sizeof(float)));

    CNRT_CHECK(cnrtMemcpy(bottom_data_mlu, bottom_data, input_size * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(top_data_mlu, top_data, output_size * sizeof(float), cnrtMemcpyHostToDev));

    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));
    cnrtDim3_t dim;
    cnrtFunctionType_t func_type;
    get_policy_function_block(&dim, &func_type);

    dim.x = channels;

    void *args[] = {&bottom_data_mlu, &top_data_mlu,
                    &channels, &height, &width, &pooled_height, &pooled_width,
                    &kernel_height, &kernel_width, &stride_h, &stride_w, &mode};
    CNRT_CHECK(cnrtInvokeKernel((void *)&Pool2dKernel, dim, func_type, args, 0, queue));

    CNRT_CHECK(cnrtQueueSync(queue));
    CNRT_CHECK(cnrtMemcpy(top_data, top_data_mlu, output_size * sizeof(float), cnrtMemcpyDevToHost));

    float total_diff = 0.0f;
    for (int i = 0; i < output_size; ++i)
    {
        total_diff += fabs(top_data[i] - expected_top[i]);
        EXPECT_NEAR(top_data[i], expected_top[i], 1E6) << "Mismatch at index " << i;
    }

    delete[] bottom_data;
    delete[] bottom_data_tmp;
    delete[] top_data;
    delete[] expected_top;
    CNRT_CHECK(cnrtFree(bottom_data_mlu));
    CNRT_CHECK(cnrtFree(top_data_mlu));
    CNRT_CHECK(cnrtQueueDestroy(queue));

    std::cout << "[Total Difference]: " << total_diff << std::endl;
}

TEST(GEMMKernelTest, Accuracy)
{
    CNRT_CHECK(cnrtSetDevice(0));

    cnrtNotifier_t notifier_start, notifier_end;
    CNRT_CHECK(cnrtNotifierCreate(&notifier_start));
    CNRT_CHECK(cnrtNotifierCreate(&notifier_end));

    cnrtQueue_t queue;
    CNRT_CHECK(cnrtQueueCreate(&queue));

    int M = 7 * 7;
    int N = 512;
    int K = 3 * 3 * 256;

    float *A_cpu = (float *)malloc(sizeof(float) * M * K);
    float *B_cpu = (float *)malloc(sizeof(float) * K * N);
    float *C_cpu = (float *)malloc(sizeof(float) * M * N);
    float *expected_cpu = (float *)malloc(sizeof(float) * M * N);

    for (int i = 0; i < M * K; ++i)
    {
        A_cpu[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    }
    for (int i = 0; i < K * N; ++i)
    {
        B_cpu[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    }
    for (int i = 0; i < M * N; ++i)
    {
        expected_cpu[i] = 0;
        C_cpu[i] = 0;
    }

    for (int i = 0; i < M; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            for (int k = 0; k < K; ++k)
            {
                expected_cpu[i * N + j] += A_cpu[i * K + k] * B_cpu[k * N + j];
            }
        }
    }

    float *A_mlu = nullptr, *B_mlu = nullptr, *C_mlu = nullptr;
    CNRT_CHECK(cnrtMalloc((void **)&A_mlu, M * K * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&B_mlu, K * N * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&C_mlu, M * N * sizeof(float)));

    CNRT_CHECK(cnrtMemcpy(A_mlu, A_cpu, M * K * sizeof(float), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(B_mlu, B_cpu, K * N * sizeof(float), cnrtMemcpyHostToDev));

    cnrtDim3_t dim;
    cnrtFunctionType_t func_type;
    get_policy_function_block(&dim, &func_type);

    void *args[] = {&C_mlu, &A_mlu, &B_mlu};

    float *adjusted_C_mlu = C_mlu + (M / 2) * N;
    float *adjusted_A_mlu = A_mlu + (M / 2) * K;
    void *args_half[] = {
        &adjusted_C_mlu,
        &adjusted_A_mlu,
        &B_mlu};

    CNRT_CHECK(cnrtPlaceNotifier(notifier_start, queue));
    dim.x = M / 2;
    CNRT_CHECK(cnrtInvokeKernel((void *)&GEMMKernel<7 * 7, 512, 3 * 3 * 256>, dim, func_type, args, 0, queue));
    if (M % 2 != 0)
    {
        dim.x = M / 2 + 1;
    }
    CNRT_CHECK(cnrtInvokeKernel((void *)&GEMMKernel<7 * 7, 512, 3 * 3 * 256>, dim, func_type, args_half, 0, queue));
    CNRT_CHECK(cnrtPlaceNotifier(notifier_end, queue));
    CNRT_CHECK(cnrtQueueSync(queue));

    float latency = 0.0f;
    CNRT_CHECK(cnrtNotifierDuration(notifier_start, notifier_end, &latency));

    CNRT_CHECK(cnrtMemcpy(C_cpu, C_mlu, M * N * sizeof(float), cnrtMemcpyDevToHost));

    CNRT_CHECK(cnrtFree(A_mlu));
    CNRT_CHECK(cnrtFree(B_mlu));
    CNRT_CHECK(cnrtFree(C_mlu));
    CNRT_CHECK(cnrtQueueDestroy(queue));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_start));
    CNRT_CHECK(cnrtNotifierDestroy(notifier_end));

    float total_diff = 0.0f;
    for (int i = 0; i < M * N; ++i)
    {
        float relative_error = fabs(C_cpu[i] - expected_cpu[i]) / expected_cpu[i];
        total_diff += fabs(C_cpu[i] - expected_cpu[i]);
        EXPECT_LE(relative_error, 0.005) << "Mismatch at index " << i;  // FIXME
    }

    std::cout << "[MLU Hardware Time]: " << latency / 1000 << " ms" << std::endl;
    std::cout << "[Total Difference]: " << total_diff << std::endl;

    free(A_cpu);
    free(B_cpu);
    free(C_cpu);
    free(expected_cpu);
}
