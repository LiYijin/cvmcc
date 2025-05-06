#pragma once
#include <torch/extension.h>
torch::Tensor diag_matmul_mlu(torch::Tensor diag, torch::Tensor mat);