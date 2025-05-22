#pragma once
#include <torch/extension.h>
torch::Tensor conv_trans_1d_ds_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
);