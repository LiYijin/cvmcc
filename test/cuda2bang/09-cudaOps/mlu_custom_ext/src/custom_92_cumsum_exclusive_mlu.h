#pragma once
#include <torch/extension.h>
torch::Tensor cumsum_exclusive_mlu(torch::Tensor x);