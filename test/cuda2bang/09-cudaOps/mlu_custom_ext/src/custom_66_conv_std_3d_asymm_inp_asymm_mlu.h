#pragma once
#include <torch/extension.h>
torch::Tensor conv_std_3d_asymm_inp_asymm_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
);