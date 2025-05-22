#pragma once
#include <torch/extension.h>
torch::Tensor conv_std_2d_sq_inp_asymm_dp_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
    );