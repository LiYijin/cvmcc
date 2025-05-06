#pragma once
#include <torch/extension.h>
torch::Tensor max_reduction_mlu(torch::Tensor x);