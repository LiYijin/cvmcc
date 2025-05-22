#pragma once
#include <torch/extension.h>
torch::Tensor conv_trans_2d_asymm_inp_sq_dps_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
);