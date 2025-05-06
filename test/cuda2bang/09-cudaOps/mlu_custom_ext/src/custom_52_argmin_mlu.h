#pragma once
#include <torch/extension.h>
torch::Tensor argmin_mlu(torch::Tensor input);