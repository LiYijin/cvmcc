#pragma once
#include <torch/extension.h>
torch::Tensor batch_norm_mlu(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float epsilon
);