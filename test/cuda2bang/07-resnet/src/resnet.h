#pragma once

#include "Layer.h"

namespace resnet {
class ResNet {
public:
  ResNet(int batch_size, int dataset_length, const float *src_model);
  ~ResNet();

  bool Initialize(const float *input);
  void Solve();
  bool Fetch(float *output);
  void Finalize();

  void LoadWeights();
  Layer *AddBasicBlock(Layer *lastLayer, int planes, int stride = 1,
                       std::pair<Layer *, Layer *> downsampleLayer =
                           std::pair<Layer *, Layer *>{nullptr, nullptr});
  Layer *MakeLayer(Layer *lastLayer, int planes, int stride);

private:
  int dataset_length;
  int batch_size;
  int imagenet_classes;
  size_t length_weights{}, length_biases{}, length_features{};
  LayerGraph layerGraph;
  const float *src_model;
  const float *input;

  d_ptr d_features;
  d_ptr d_weights;
  d_ptr d_biases;
};
} // namespace resnet
