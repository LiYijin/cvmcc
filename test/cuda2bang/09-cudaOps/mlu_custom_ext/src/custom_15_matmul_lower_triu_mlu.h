#pragma once
#include <torch/extension.h>
torch::Tensor matmul_lower_triu_mlu(torch::Tensor A, torch::Tensor B);