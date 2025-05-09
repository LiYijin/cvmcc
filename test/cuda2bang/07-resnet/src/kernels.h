#pragma once

void add(float *output, float *a, float *b, int elem_num);
void relu(float *out, float *in, int elem_num);
void batchnorm(float *output, float *input, float *scales,
    float *biases, int channel_num, int image_size);