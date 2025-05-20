#pragma once
#include <torch/extension.h>
torch::Tensor avg_pool1d_mlu(torch::Tensor x);