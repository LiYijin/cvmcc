#pragma once
#include <torch/extension.h>
torch::Tensor frobenius_norm_mlu(torch::Tensor input);