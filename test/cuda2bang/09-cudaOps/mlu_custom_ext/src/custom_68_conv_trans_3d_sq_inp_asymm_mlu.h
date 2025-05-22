#pragma once
#include <torch/extension.h>
torch::Tensor conv_trans_3d_sq_inp_asymm_mlu(torch::Tensor input,torch::Tensor weight,torch::Tensor bias);