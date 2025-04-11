#include <cmath>
#include <algorithm>
#include <cassert>
#include <iostream>
#include <fstream>
#include <functional>

#include <cnrt.h>
#include <cnnl.h>

#include "Layer.h"
#include "kernels.h"
#include "common.h"

using namespace resnet;

void cnnlCheck(cnnlStatus_t result,
               char const *const func,
               const char *const file,
               int const line)
{
    if (result)
    {
        printf("CNNL Error: %s in %s\n", cnnlGetErrorString(result), func);
        exit(-1);
    }
}

#define CNNL_CHECK(val) cnnlCheck((val), #val, __FILE__, __LINE__)

namespace resnet
{
    // LayerGraph
    void LayerGraph::AddEdge(Layer *from, Layer *to)
    {
        layerCollection_.insert(from);
        layerCollection_.insert(to);
        edgeGraph_[from].emplace_back(to);
        invEdgeGraph_[to].emplace_back(from);
    }
    void LayerGraph::TopoSort()
    {
        assert(invEdgeGraph_.size() > 0);
        std::queue<Layer *> que;
        std::map<Layer *, int> indegrees;
        std::vector<Layer *>().swap(layers_); // clear layers_

        for (auto node : layerCollection_)
        {
            indegrees[node] = 0;
        }

        for (auto edgeSet : invEdgeGraph_)
        {
            for (auto node : edgeSet.second)
            {
                indegrees[node]++;
            }
        }

        for (auto node : layerCollection_)
        {
            if (indegrees[node] == 0)
            {
                que.push(node);
            }
        }

        while (!que.empty())
        {
            Layer *srcNode = que.front();
            layers_.emplace_back(srcNode);
            que.pop();
            for (auto dstNode : invEdgeGraph_[srcNode])
            {
                int ind = --indegrees[dstNode];
                if (ind == 0)
                {
                    que.push(dstNode);
                }
            }
        }

        std::reverse(layers_.begin(), layers_.end());
    }

    // Layer
    // Forward: Launch MLU kernel
    void Conv2d::Forward()
    {
        // printf("[Conv2d]\n");
        int H = in_shape[2], W = in_shape[3], C = in_shape[1], N = in_shape[0];
        int K = kernel_size, CO = out_channels, S = stride, P = padding;

        int PH = H + 2 * P, PW = W + 2 * P;
        int countAPadding = PH * PW * C; // image_size_after_padding
        int radiusF = (K - 1) / 2;
        int countF = K * K * C;
        int totalF = K * K * C * CO;

        int L = (H - K + 2 * P) / S + 1; // H_out
        int M = (W - K + 2 * P) / S + 1; // W_out
        int countRet = L * M * CO;

        int countAKnum = L * M; // image_size_out
        int countAc = countAKnum * countF;

        // Prepare device data
        cnrtQueue_t queue;
        CNRT_CHECK(cnrtQueueCreate(&queue));

        cnrtDim3_t dim;
        cnrtFunctionType_t func_type;
        get_policy_function_block(&dim, &func_type);

        d_ptr input_padding;
        d_ptr input_col;
        d_ptr filter_trans;
        d_ptr output_col;
        CNRT_CHECK(cnrtMalloc((void **)&input_padding, countAPadding * sizeof(d_type)));
        CNRT_CHECK(cnrtMalloc((void **)&input_col, countAc * sizeof(d_type)));
        CNRT_CHECK(cnrtMalloc((void **)&filter_trans, totalF * sizeof(d_type)));
        CNRT_CHECK(cnrtMalloc((void **)&output_col, countRet * sizeof(d_type)));

        // Calculation
        // 1. Padding
        if (P > 0)
        {
            for (int i = 0; i < C; i++)
            {
                int block_num = 32;
                dim.x = PH * PW / block_num;
                float *src_mlu_ptr = this->input + i * H * W;
                float *dst_mlu_ptr = input_padding + i * PH * PW;
                void *args[] = {&src_mlu_ptr, &dst_mlu_ptr, &H, &W, &P};
                CNRT_CHECK(cnrtInvokeKernel((void *)&paddingNaive, dim, func_type, args, 0, queue));
            }
            // dim.x = C;

            // void *args[] = {&this->input, &input_padding};
            // if (H == 224 && W == 224 && P == 3)
            // {
            //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<224, 224, 3>, dim, func_type, args, 0, queue));
            // }
            // else if (H == 112 && W == 112 && P == 3)
            // {
            //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<112, 112, 3>, dim, func_type, args, 0, queue));
            // }
            // else if (H == 112 && W == 112 && P == 1)
            // {
            //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<112, 112, 1>, dim, func_type, args, 0, queue));
            // }
            // else if (H == 56 && W == 56 && P == 1)
            // {
            //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<56, 56, 1>, dim, func_type, args, 0, queue));
            // }
            // else if (H == 28 && W == 28 && P == 1)
            // {
            //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<28, 28, 1>, dim, func_type, args, 0, queue));
            // }
            // else if (H == 14 && W == 14 && P == 1)
            // {
            //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<14, 14, 1>, dim, func_type, args, 0, queue));
            // }
            // else if (H == 7 && W == 7 && P == 1)
            // {
            //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<7, 7, 1>, dim, func_type, args, 0, queue));
            // }
        }

        // 2. Im2Col
        unsigned int KERNELS_NUM = L * M * C;

        dim.x = 1;
        dim.y = 1;

        if (P == 0)
        {
            void *args[] = {&input_col, &this->input,
                            &KERNELS_NUM, &radiusF, &countF,
                            &L, &M, &H, &W, &K, &C, &S};
            dim.x = C;
            CNRT_CHECK(cnrtInvokeKernel((void *)&Im2ColKernel, dim, func_type, args, 0, queue));
        }
        else
        {
            void *args[] = {&input_col, &input_padding,
                            &KERNELS_NUM, &radiusF, &countF,
                            &L, &M, &PH, &PW, &K, &C, &S};
            dim.x = C;
            CNRT_CHECK(cnrtInvokeKernel((void *)&Im2ColKernel, dim, func_type, args, 0, queue));
        }

        // 3. Filter Trans
        int ge_m = countAKnum;
        int ge_k = K * K * C;
        int ge_n = CO;

        dim.x = 512;

        for (int i = 0; i < (ge_n * ge_k) / 512; i++)
        {
            int offset = i * 512;
            void *args[] = {&this->weights, &filter_trans, &ge_n, &ge_k, &offset};
            CNRT_CHECK(cnrtInvokeKernel((void *)&transposeNaive, dim, func_type, args, 0, queue));
        }

        // dim.x = ge_k;

        // void *args[] = {&this->weights, &filter_trans};
        // if (ge_n == 64 && ge_k == 7 * 7 * 3)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<64, 7 * 7 * 3>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 1 && ge_k == 512)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<1, 512>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 64 && ge_k == 3 * 3 * 64)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<64, 3 * 3 * 64>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 128 && ge_k == 3 * 3 * 64)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<128, 3 * 3 * 64>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 128 && ge_k == 1 * 1 * 64)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<128, 1 * 1 * 64>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 128 && ge_k == 3 * 3 * 128)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<128, 3 * 3 * 128>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 256 && ge_k == 3 * 3 * 128)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<256, 3 * 3 * 128>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 256 && ge_k == 3 * 3 * 256)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<256, 3 * 3 * 256>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 256 && ge_k == 1 * 1 * 128)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<256, 1 * 1 * 128>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 512 && ge_k == 3 * 3 * 256)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<512, 3 * 3 * 256>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 512 && ge_k == 3 * 3 * 512)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<512, 3 * 3 * 512>, dim, func_type, args, 0, queue));
        // }
        // else if (ge_n == 512 && ge_k == 1 * 1 * 256)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<512, 1 * 1 * 256>, dim, func_type, args, 0, queue));
        // }

        // 4. GEMM: output_col = input_col * filter_trans

        // CNNL
        // Create CNNL Handle
        cnnlHandle_t handle;
        CNNL_CHECK(cnnlCreate(&handle));
        CNNL_CHECK(cnnlSetQueue(handle, queue));

        int input_col_shape[2] = {ge_m, ge_k};
        int filter_trans_shape[2] = {ge_k, ge_n};
        int output_col_shape[2] = {ge_m, ge_n};

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // Create tensor desc
        cnnlTensorDescriptor_t desc_input_col;
        CNNL_CHECK(cnnlCreateTensorDescriptor(&desc_input_col));
        CNNL_CHECK(cnnlSetTensorDescriptor(desc_input_col, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2, input_col_shape));

        cnnlTensorDescriptor_t desc_filter_trans;
        CNNL_CHECK(cnnlCreateTensorDescriptor(&desc_filter_trans));
        CNNL_CHECK(cnnlSetTensorDescriptor(desc_filter_trans, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2, filter_trans_shape));

        cnnlTensorDescriptor_t desc_output_col;
        CNNL_CHECK(cnnlCreateTensorDescriptor(&desc_output_col));
        CNNL_CHECK(cnnlSetTensorDescriptor(desc_output_col, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2, output_col_shape));

        // Invoker Kernel
        CNNL_CHECK(cnnlMatMul(handle, false, false, &alpha, desc_input_col, input_col, desc_filter_trans, filter_trans, &beta, desc_output_col, output_col));

        // Destroy
        CNNL_CHECK(cnnlDestroyTensorDescriptor(desc_input_col));
        CNNL_CHECK(cnnlDestroyTensorDescriptor(desc_filter_trans));
        CNNL_CHECK(cnnlDestroyTensorDescriptor(desc_output_col));
        CNNL_CHECK(cnnlDestroy(handle));

        // 5. Output Trans
        dim.x = 512;

        for (int i = 0; i < (ge_m * ge_n) / 512; i++)
        {
            int offset = i * 512;
            void *args[] = {&output_col, &this->output, &ge_m, &ge_n, &offset};
            CNRT_CHECK(cnrtInvokeKernel((void *)&transposeNaive, dim, func_type, args, 0, queue));
        }
        // dim.x = ge_n;

        // void *args2[] = {&output_col, &this->output};
        // if (ge_m == 112 * 112 && ge_n == 64)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<112 * 112, 64>, dim, func_type, args2, 0, queue));
        // }
        // else if (ge_m == 1000 && ge_n == 1)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<1000, 1>, dim, func_type, args2, 0, queue));
        // }
        // else if (ge_m == 56 * 56 && ge_n == 64)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<56 * 56, 64>, dim, func_type, args2, 0, queue));
        // }
        // else if (ge_m == 28 * 28 && ge_n == 128)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<28 * 28, 128>, dim, func_type, args2, 0, queue));
        // }
        // else if (ge_m == 14 * 14 && ge_n == 256)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<14 * 14, 256>, dim, func_type, args2, 0, queue));
        // }
        // else if (ge_m == 7 * 7 && ge_n == 512)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&TransposeKernel<7 * 7, 512>, dim, func_type, args2, 0, queue));
        // }

        CNRT_CHECK(cnrtFree(input_padding));
        CNRT_CHECK(cnrtFree(input_col));
        CNRT_CHECK(cnrtFree(filter_trans));
        CNRT_CHECK(cnrtFree(output_col));

        CNRT_CHECK(cnrtQueueDestroy(queue));

        // d_ptr output_check = new d_type[10];
        // CNRT_CHECK(cnrtMemcpy(output_check, this->output, 10 * sizeof(d_type), cnrtMemcpyDevToHost));
        // for (int i = 0; i < 10; i++)
        // {
        //     printf("%f ", output_check[i]);
        // }
        // printf("...\n");
        // delete[] output_check;
    }
    void BatchNorm2d::Forward()
    {
        // printf("[BatchNorm2d]\n");
        int N = in_shape[0], C = in_shape[1], H = in_shape[2], W = in_shape[3];
        int image_size = H * W;
        int elem_num = N * C * image_size;

        // Prepare device data
        cnrtQueue_t queue;
        CNRT_CHECK(cnrtQueueCreate(&queue));

        cnrtDim3_t dim;
        cnrtFunctionType_t func_type;
        get_policy_function_block(&dim, &func_type);

        // Calculation
        for (int i = 0; i < C; i++)
        {
            int offset = i * image_size;
            void *args[] = {&this->input, &this->output, &this->weights, &this->biases, &N, &C, &image_size, &offset};
            CNRT_CHECK(cnrtInvokeKernel((void *)&batchnorm2d_v5, dim, func_type, args, 0, queue));
        }

        CNRT_CHECK(cnrtQueueDestroy(queue));

        // d_ptr output_check = new d_type[10];
        // CNRT_CHECK(cnrtMemcpy(output_check, this->output, 10 * sizeof(d_type), cnrtMemcpyDevToHost));
        // for (int i = 0; i < 10; i++)
        // {
        //     printf("%f ", output_check[i]);
        // }
        // printf("...\n");
        // delete[] output_check;
    }
    void InplaceRelu::Forward()
    {
        // printf("[InplaceRelu]\n");
        int elem_num = shape4_size(in_shape);

        // Prepare device data
        cnrtQueue_t queue;
        CNRT_CHECK(cnrtQueueCreate(&queue));

        cnrtDim3_t dim;
        cnrtFunctionType_t func_type;
        get_policy_function_block(&dim, &func_type);

        // Calculation
        void *args[] = {&this->input, &this->output, &elem_num};
        CNRT_CHECK(cnrtInvokeKernel((void *)&relu, dim, func_type, args, 0, queue));

        CNRT_CHECK(cnrtQueueDestroy(queue));

        // d_ptr output_check = new d_type[10];
        // CNRT_CHECK(cnrtMemcpy(output_check, this->output, 10 * sizeof(d_type), cnrtMemcpyDevToHost));
        // for (int i = 0; i < 10; i++)
        // {
        //     printf("%f ", output_check[i]);
        // }
        // printf("...\n");
        // delete[] output_check;
    }
    void Pool2d::Forward()
    {
        // printf("[Pool2d]\n");
        int H = in_shape[2], W = in_shape[3], C = in_shape[1], N = in_shape[0];
        int P = padding, K = kernel_size, S = stride;
        int PH = H + 2 * P, PW = W + 2 * P;
        int in_elem_num = shape4_size(in_shape);
        int out_elem_num = shape4_size(out_shape);

        // Prepare device data
        cnrtQueue_t queue;
        CNRT_CHECK(cnrtQueueCreate(&queue));

        cnrtDim3_t dim;
        cnrtFunctionType_t func_type;
        get_policy_function_block(&dim, &func_type);

        d_ptr input_padding;
        CNRT_CHECK(cnrtMalloc((void **)&input_padding, out_elem_num * sizeof(d_type)));

        // Calculation
        // 1. Padding
        for (int i = 0; i < C; i++)
        {
            int block_num = 32;
            dim.x = PH * PW / block_num;
            float *src_mlu_ptr = this->input + i * H * W;
            float *dst_mlu_ptr = input_padding + i * PH * PW;
            void *args[] = {&src_mlu_ptr, &dst_mlu_ptr, &H, &W, &P};
            CNRT_CHECK(cnrtInvokeKernel((void *)&paddingNaive, dim, func_type, args, 0, queue));
        }

        // if (H == 224 && W == 224 && P == 3)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<224, 224, 3>, dim, func_type, args, 0, queue));
        // }
        // else if (H == 112 && W == 112 && P == 3)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<112, 112, 3>, dim, func_type, args, 0, queue));
        // }
        // else if (H == 56 && W == 56 && P == 1)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<56, 56, 1>, dim, func_type, args, 0, queue));
        // }
        // else if (H == 28 && W == 28 && P == 1)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<28, 28, 1>, dim, func_type, args, 0, queue));
        // }
        // else if (H == 14 && W == 14 && P == 1)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<14, 14, 1>, dim, func_type, args, 0, queue));
        // }
        // else if (H == 7 && W == 7 && P == 1)
        // {
        //     CNRT_CHECK(cnrtInvokeKernel((void *)&PaddingKernel<7, 7, 1>, dim, func_type, args, 0, queue));
        // }

        // 2. Pool
        int mode = MODE == PoolType::MAX ? 0 : 1;

        dim.x = C;

        void *args1[] = {&input_padding, &this->output,
                         &C, &PH, &PW, &out_shape[2], &out_shape[3],
                         &K, &K, &S, &S, &mode};
        CNRT_CHECK(cnrtInvokeKernel((void *)&Pool2dKernel, dim, func_type, args1, 0, queue));

        CNRT_CHECK(cnrtFree(input_padding));

        CNRT_CHECK(cnrtQueueDestroy(queue));

        // d_ptr output_check = new d_type[10];
        // CNRT_CHECK(cnrtMemcpy(output_check, this->output, 10 * sizeof(d_type), cnrtMemcpyDevToHost));
        // for (int i = 0; i < 10; i++)
        // {
        //     printf("%f ", output_check[i]);
        // }
        // printf("...\n");
        // delete[] output_check;
    }
    void Residual::Forward()
    {
        // printf("[Residual]\n");
        int in_elem_num = shape4_size(in_shape);

        // Prepare device data
        cnrtQueue_t queue;
        CNRT_CHECK(cnrtQueueCreate(&queue));

        cnrtDim3_t dim;
        cnrtFunctionType_t func_type;
        get_policy_function_block(&dim, &func_type);

        // Calculation
        void *args[] = {&this->src0->output, &this->src1->output, &this->output, &in_elem_num};
        CNRT_CHECK(cnrtInvokeKernel((void *)&add, dim, func_type, args, 0, queue));

        CNRT_CHECK(cnrtQueueDestroy(queue));

        // d_ptr output_check = new d_type[10];
        // CNRT_CHECK(cnrtMemcpy(output_check, this->output, 10 * sizeof(d_type), cnrtMemcpyDevToHost));
        // for (int i = 0; i < 10; i++)
        // {
        //     printf("%f ", output_check[i]);
        // }
        // printf("...\n");
        // delete[] output_check;
    }
    void Linear::Forward()
    {
        // printf("[Linear]\n");
        int IN_SHAPE = 512;
        int OUT_SHAPE = 1000;
        int FC_N = 1;
        int in_elem_num = shape4_size(in_shape);
        int out_elem_num = shape4_size(out_shape);

        // Prepare device data
        cnrtQueue_t queue;
        CNRT_CHECK(cnrtQueueCreate(&queue));

        cnrtDim3_t dim;
        cnrtFunctionType_t func_type;
        get_policy_function_block(&dim, &func_type);

        // Calculation
        // 1. GEMM: this->output = this->weights * this->input
        int ge_m = OUT_SHAPE;
        int ge_k = IN_SHAPE;
        int ge_n = FC_N;

        // CNNL
        // Create CNNL Handle
        cnnlHandle_t handle;
        CNNL_CHECK(cnnlCreate(&handle));
        CNNL_CHECK(cnnlSetQueue(handle, queue));

        int input_col_shape[2] = {ge_k, ge_n};
        int weight_shape[2] = {ge_m, ge_k};
        int output_col_shape[2] = {ge_m, ge_n};

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // Create tensor desc
        cnnlTensorDescriptor_t desc_input_col;
        CNNL_CHECK(cnnlCreateTensorDescriptor(&desc_input_col));
        CNNL_CHECK(cnnlSetTensorDescriptor(desc_input_col, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2, input_col_shape));

        cnnlTensorDescriptor_t desc_weight;
        CNNL_CHECK(cnnlCreateTensorDescriptor(&desc_weight));
        CNNL_CHECK(cnnlSetTensorDescriptor(desc_weight, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2, weight_shape));

        cnnlTensorDescriptor_t desc_output_col;
        CNNL_CHECK(cnnlCreateTensorDescriptor(&desc_output_col));
        CNNL_CHECK(cnnlSetTensorDescriptor(desc_output_col, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2, output_col_shape));

        // Invoker Kernel
        CNNL_CHECK(cnnlMatMul(handle, false, false, &alpha, desc_weight, this->weights, desc_input_col, this->input, &beta, desc_output_col, this->output));

        // Destroy
        CNNL_CHECK(cnnlDestroyTensorDescriptor(desc_input_col));
        CNNL_CHECK(cnnlDestroyTensorDescriptor(desc_weight));
        CNNL_CHECK(cnnlDestroyTensorDescriptor(desc_output_col));
        CNNL_CHECK(cnnlDestroy(handle));

        // 2. Add
        dim.x = 1;
        dim.y = 1;

        void *args1[] = {&this->biases, &this->output, &this->output, &out_elem_num};
        CNRT_CHECK(cnrtInvokeKernel((void *)&add, dim, func_type, args1, 0, queue));

        CNRT_CHECK(cnrtQueueDestroy(queue));

        // d_ptr output_check = new d_type[10];
        // CNRT_CHECK(cnrtMemcpy(output_check, this->output, 10 * sizeof(d_type), cnrtMemcpyDevToHost));
        // for (int i = 0; i < 10; i++)
        // {
        //     printf("%f ", output_check[i]);
        // }
        // printf("...\n");
        // delete[] output_check;
    }

    void Softmax::Forward()
    {
        // printf("[Softmax]\n");

        int classes = 1000;

        // Prepare device data
        cnrtQueue_t queue;
        CNRT_CHECK(cnrtQueueCreate(&queue));

        // CNNL
        int shape[3] = {1000, 1, 1};

        // Create CNNL Handle
        cnnlHandle_t handle;
        CNNL_CHECK(cnnlCreate(&handle));
        CNNL_CHECK(cnnlSetQueue(handle, queue));

        // Create opeator desc
        cnnlConvolutionDescriptor_t softmax_desc;
        cnnlCreateConvolutionDescriptor(&softmax_desc);

        cnnlSoftmaxAlgorithm_t algo = CNNL_SOFTMAX_ACCURATE;

        // Create tensor desc
        cnnlTensorDescriptor_t desc_input;
        CNNL_CHECK(cnnlCreateTensorDescriptor(&desc_input));
        CNNL_CHECK(cnnlSetTensorDescriptor(desc_input, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 3, shape));

        cnnlTensorDescriptor_t desc_output;
        CNNL_CHECK(cnnlCreateTensorDescriptor(&desc_output));
        CNNL_CHECK(cnnlSetTensorDescriptor(desc_output, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 3, shape));

        // Invoker Kernel
        CNNL_CHECK(cnnlSoftmaxForward(handle,
                                      algo, CNNL_SOFTMAX_MODE_HIGH_DIMENSION,
                                      (void *)1, desc_input, this->input,
                                      (void *)1, desc_output, this->output));

        // Destroy
        CNNL_CHECK(cnnlDestroyConvolutionDescriptor(softmax_desc));
        CNNL_CHECK(cnnlDestroyTensorDescriptor(desc_input));
        CNNL_CHECK(cnnlDestroyTensorDescriptor(desc_output));
        CNNL_CHECK(cnnlDestroy(handle));

        CNRT_CHECK(cnrtQueueDestroy(queue));

        // d_ptr output_check = new d_type[10];
        // CNRT_CHECK(cnrtMemcpy(output_check, this->output, 10 * sizeof(d_type), cnrtMemcpyDevToHost));
        // for (int i = 0; i < 10; i++)
        // {
        //     printf("%f ", output_check[i]);
        // }
        // printf("...\n");
        // delete[] output_check;
    }

    void Split::Forward()
    {
        // printf("[Split]\n");
        int elem_num = shape4_size(in_shape);

        CNRT_CHECK(cnrtMemcpy(this->outputLayer1->input, this->input, elem_num * sizeof(d_type), cnrtMemcpyDevToDev));
        CNRT_CHECK(cnrtMemcpy(this->outputLayer2->input, this->input, elem_num * sizeof(d_type), cnrtMemcpyDevToDev));
    }
} // namespace resnet