#pragma once
#include <torch/extension.h>
torch::Tensor conv_pointwise_2d_mlu(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias
);