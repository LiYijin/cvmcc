#pragma once
#include <torch/extension.h>
torch::Tensor conv_trans_2d_asymm_inp_asymm_sgpd_mlu(
    torch::Tensor input,
    torch::Tensor weight
);