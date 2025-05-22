#pragma once
#include <torch/extension.h>
torch::Tensor conv_depthwise_separable_2d_mlu(
    torch::Tensor input,
    torch::Tensor depthwise_weight,
    torch::Tensor pointwise_weight,
    torch::Tensor depthwise_bias,
    torch::Tensor pointwise_bias);