#pragma once
#include <torch/extension.h>
torch::Tensor group_norm_mlu(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta);