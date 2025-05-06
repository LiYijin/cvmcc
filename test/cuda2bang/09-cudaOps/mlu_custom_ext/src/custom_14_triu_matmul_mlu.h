#pragma once
#include <torch/extension.h>
torch::Tensor triu_matmul_mlu(torch::Tensor A, torch::Tensor B);