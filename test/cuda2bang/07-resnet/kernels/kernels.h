#pragma once

// void AddKernel(float *, const float *,
//                const float *, const int);
void add(float *a, float *b, float *output, int block_size);
// void InplaceReluKernel(float *, float *, const int);
void relu(float *inp, float *out, int block_size);
// void BatchNorm2dKernel(float *, float *, float *, float *,
//                                       const int, const int, const int, const int);
void batchnorm2d_v5(float *inp, float *out, float *weight, float *bias,
                    const int batch_size, const int channel_num, const int image_size,
                    const int offset);
// template <int, int, int>
// void PaddingKernel(float *, float *);
void paddingNaive(float *inp, float *out, int H, int W, int P);

// template <int, int>
// void TransposeKernel(float *, float *);
void transposeNaive(float *A, float *B, int M, int N, int offset);

void Im2ColKernel(float *, float *,
                  int, int, int, int, int,
                  int, int, int, int, int);
void Pool2dKernel(float *, float *,
                  int, int, int, int, int,
                  int, int, int, int, int);

template <int, int, int>
void GEMMKernel(float *, float *, float *);