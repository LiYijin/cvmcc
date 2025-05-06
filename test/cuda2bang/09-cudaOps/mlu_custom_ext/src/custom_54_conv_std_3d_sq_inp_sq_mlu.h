#pragma once
#include <torch/extension.h>
torch::Tensor conv_std_3d_sq_inp_sq_mlu(
    torch::Tensor input,
    torch::Tensor weight);