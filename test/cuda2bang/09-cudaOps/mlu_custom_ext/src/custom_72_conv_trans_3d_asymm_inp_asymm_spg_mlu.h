#pragma once
#include <torch/extension.h>
torch::Tensor conv_trans_3d_asymm_inp_asymm_spg_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
);