#pragma once
#include <torch/extension.h>
torch::Tensor batched_matmul_mlu(torch::Tensor A, torch::Tensor B);