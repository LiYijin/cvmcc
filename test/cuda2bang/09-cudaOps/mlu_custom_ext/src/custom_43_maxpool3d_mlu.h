#pragma once
#include <torch/extension.h>
torch::Tensor maxpool3d_mlu(
    torch::Tensor input
);