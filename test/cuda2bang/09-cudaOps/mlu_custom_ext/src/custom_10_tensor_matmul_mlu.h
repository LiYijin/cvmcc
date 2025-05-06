#pragma once
#include <torch/extension.h>
torch::Tensor tensor_matmul_mlu(torch::Tensor A, torch::Tensor B);