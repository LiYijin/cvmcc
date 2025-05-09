#pragma once
#include <torch/extension.h>
torch::Tensor min_reduction_mlu(torch::Tensor input);