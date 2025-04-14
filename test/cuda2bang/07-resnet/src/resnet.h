#pragma once

#include "Layer.h"

namespace resnet
{    
    class ResNet
    {
    public:
        ResNet(int batch_size, int dataset_length, std::vector<d_type> src_model);
        ~ResNet();

        bool Initialize(std::vector<d_type> input);
        void Solve();
        bool Fetch(std::vector<d_type>& output);
        void Finalize();

        void LoadWeights(bool load = false);
        Layer *AddBasicBlock(Layer *lastLayer, int planes,
                             int stride = 1,
                             std::pair<Layer *, Layer *> downsampleLayer =
                                 std::pair<Layer *, Layer *>{nullptr, nullptr});
        Layer *MakeLayer(Layer *lastLayer, int planes, int stride);

    private:
        int dataset_length;
        int batch_size;
        int imagenet_classes;
        size_t length_weights{}, length_biases{}, length_features{};
        LayerGraph layerGraph;
        std::vector<d_type> src_model;
        std::vector<d_type> input;

        d_ptr d_features;
        d_ptr d_weights;
        d_ptr d_biases;
    };
} // namespace resnet
