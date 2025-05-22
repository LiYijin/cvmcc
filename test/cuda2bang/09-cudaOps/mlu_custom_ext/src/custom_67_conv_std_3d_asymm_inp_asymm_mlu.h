#pragma once
#include <torch/extension.h>
torch::Tensor conv_std_1d_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
);