#pragma once
#include <torch/extension.h>
torch::Tensor conv_transposed_2d_asymm_inp_sq_mlu(
    torch::Tensor input,
    torch::Tensor weight
);