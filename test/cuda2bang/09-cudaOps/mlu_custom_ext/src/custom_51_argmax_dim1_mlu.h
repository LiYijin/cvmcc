#pragma once
#include <torch/extension.h>
torch::Tensor argmax_dim1_mlu(torch::Tensor input);