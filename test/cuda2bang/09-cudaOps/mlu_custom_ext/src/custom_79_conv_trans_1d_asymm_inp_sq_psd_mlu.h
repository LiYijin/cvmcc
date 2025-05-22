#pragma once
#include <torch/extension.h>
torch::Tensor conv_trans_1d_asymm_inp_sq_psd_mlu(torch::Tensor input,torch::Tensor weight,torch::Tensor bias);