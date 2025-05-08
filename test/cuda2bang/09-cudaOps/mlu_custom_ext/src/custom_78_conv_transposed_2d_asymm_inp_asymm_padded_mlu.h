#pragma once
#include <torch/extension.h>
torch::Tensor conv_transposed_2d_asymm_inp_asymm_padded_mlu(
    torch::Tensor input,
    torch::Tensor weight
);