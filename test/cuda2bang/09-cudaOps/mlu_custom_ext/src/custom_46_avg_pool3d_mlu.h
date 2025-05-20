#pragma once
#include <torch/extension.h>
torch::Tensor avg_pool3d_mlu(torch::Tensor input);