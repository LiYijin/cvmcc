#pragma once
#include <torch/extension.h>
torch::Tensor avg_pool2d_mlu_forward(torch::Tensor input);