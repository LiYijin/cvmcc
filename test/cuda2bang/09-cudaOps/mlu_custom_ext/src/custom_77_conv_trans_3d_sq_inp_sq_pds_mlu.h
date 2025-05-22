#pragma once
#include <torch/extension.h>
torch::Tensor conv_trans_3d_sq_inp_sq_pds_mlu(torch::Tensor input,torch::Tensor weight,torch::Tensor bias);