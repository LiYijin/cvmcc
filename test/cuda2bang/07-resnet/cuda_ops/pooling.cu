template <int pool_type, int pool_size, int padding, int stride, int batch_size, int channel_num, int height, int width>
__global__ void pooling_v2(float * in, float * out)
{
    const int output_height = (height - pool_size + 2 * padding) / stride + 1;
    const int output_width = (width - pool_size + 2 * padding) / stride + 1;
    float result = 0;

    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= batch_size * channel_num * output_height * output_width) {
        return;
    }
    int p = pos;
    const int pos_y = p % output_width; p /= output_width;
    const int pos_x = p % output_height; p /= output_height;
    const int channel_idx = p % channel_num; p /= channel_num;
    const int batch_idx = p;
    // [batch_idx][channel_idx][pos_x * stride - padding +: pool_size][pos_y * stride - padding +: pool_size]
    int avg_count = 0;
#pragma unroll
    for (int i = 0; i < pool_size; i++) {
#pragma unroll
        for (int j = 0; j < pool_size; j++) {
            int ii = (pos_x * stride - padding + i);
            int jj = (pos_y * stride - padding + j);
            const int idx =     batch_idx * (channel_num * height * width)
                            +   channel_idx * (height * width)
                            +   ii * (width)
                            +   jj;
            
            const float d = (ii < 0 || ii >= height || jj < 0 || jj >= width) ? 0 : in[idx];
            if (pool_type == 0) {
                result = (result > d ? result : d);
            } else if (pool_type == 1) {
                result += d;
                avg_count++;
            }
        }
    }
    if (pool_type == 1) {
        result /= (avg_count);
    }
    out[pos] = result;
}

template __global__ void pooling_v2<0, 3, 1, 2, 1, 64, 112, 112>(float * in, float * out);
template __global__ void pooling_v2<1, 7, 0, 1, 1, 512, 7, 7>(float * in, float * out);