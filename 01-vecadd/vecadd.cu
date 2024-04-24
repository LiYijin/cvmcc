#include <iostream>
#include <cuda_runtime.h>

__global__ void vecadd(const float* a, const float* b, float* c, int numElements) {
    int i = threadIdx.x;
    // if (i < numElements) {
    //     c[i] = a[i] + b[i];
    // }
    c[i] = a[i] + b[i];
    // for(int j = 0; j < 1000; j++) {
    //     c[i] = c[i] + j;
    // }
}

int main() {
    const int N = 512; // 向量长度
    float a[N], b[N], c[N]; // 输入和输出向量

    // 初始化输入向量 a 和 b
    for (int i = 0; i < N; ++i) {
        a[i] = i;
        b[i] = i * 2;
    }

    float *dev_a, *dev_b, *dev_c; // 设备端向量

    // 在设备上分配内存
    cudaMalloc((void**)&dev_a, N * sizeof(float));
    cudaMalloc((void**)&dev_b, N * sizeof(float));
    cudaMalloc((void**)&dev_c, N * sizeof(float));

    // 将数据从主机复制到设备
    cudaMemcpy(dev_a, a, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dev_b, b, N * sizeof(float), cudaMemcpyHostToDevice);

    // 启动 CUDA kernel
    vecadd<<<1, 512>>>(dev_a, dev_b, dev_c, N);

    // 将结果从设备复制回主机
    cudaMemcpy(c, dev_c, N * sizeof(float), cudaMemcpyDeviceToHost);

    // 打印输出向量 c 的部分内容
    for (int i = 0; i < N; ++i) {
        printf("%f ", c[i]);
    }
    printf("\n");

    // 释放设备端内存
    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_c);

    return 0;
}