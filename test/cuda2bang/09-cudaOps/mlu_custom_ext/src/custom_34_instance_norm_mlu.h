#pragma once
#include <torch/extension.h>
torch::Tensor instance_norm_mlu(
    torch::Tensor x, torch::Tensor gamma, torch::Tensor beta);