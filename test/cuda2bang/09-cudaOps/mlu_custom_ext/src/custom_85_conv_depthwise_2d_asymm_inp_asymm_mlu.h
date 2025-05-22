#pragma once
#include <torch/extension.h>
torch::Tensor conv_depthwise_2d_asymm_inp_asymm_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias);