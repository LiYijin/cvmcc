#pragma once
#include <torch/extension.h>
torch::Tensor hardtanh_mlu(torch::Tensor input);