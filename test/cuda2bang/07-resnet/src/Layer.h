#pragma once

#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <vector>
#include <sstream>
#include <functional>
#include <cmath>

#include "common.h"

typedef float *d_ptr;
typedef float d_type;

namespace resnet
{
    typedef std::array<int, 4> shape4_t; // NCHW

    inline static int shape4_size(const shape4_t &shape_)
    {
        return shape_[0] * shape_[1] * shape_[2] * shape_[3];
    }

    enum class LayerType
    {
        Conv2d,
        BatchNorm2d,
        InplaceRelu,
        Pool2d, // MaxPool, AvgPool
        Residual,
        Linear, // Fully Connected Layer
        Softmax,
        Split,
    };

    enum class PoolType
    {
        MAX,
        AVG
    };

    class Layer
    {
    public:
        Layer() {};
        virtual ~Layer() {};

        d_ptr GetInput() { return input; }
        d_ptr GetOutput() { return output; }
        LayerType GetLayerType() { return layerType; };

        virtual void InitFeatureShape() = 0;
        virtual void InitWeightsShape() = 0;
        virtual void Forward() = 0;

        shape4_t in_shape, out_shape, weights_shape, biases_shape;

        d_ptr input;
        d_ptr output;
        d_ptr weights;
        d_ptr biases;

        LayerType layerType;
    };

    class LayerGraph
    {
    public:
        LayerGraph() {};
        void AddEdge(Layer *from, Layer *to);
        void TopoSort();

        std::vector<Layer *> layers_; // In reversed inverse-topological
        std::set<Layer *> layerCollection_;
        std::map<Layer *, std::vector<Layer *>> edgeGraph_, invEdgeGraph_;
    };

    class Conv2d : public Layer
    {
    public:
        Conv2d(const int out_channels, const int kernel_size, bool bias = true,
               const int stride = 1, const int padding = 0, const int dilation = 1)
            : out_channels(out_channels), kernel_size(kernel_size), stride(stride), padding(padding), dilation(dilation), bias(bias)
        {
            layerType = LayerType::Conv2d;
        }

        ~Conv2d() {}

        virtual void InitFeatureShape() override
        {
            out_shape[0] = in_shape[0];
            out_shape[1] = out_channels;
            out_shape[2] = (in_shape[2] + 2 * padding - kernel_size) / stride + 1;
            out_shape[3] = (in_shape[3] + 2 * padding - kernel_size) / stride + 1;
        };
        virtual void InitWeightsShape() override
        {
            weights_shape[0] = out_channels;
            weights_shape[1] = in_shape[1];
            weights_shape[2] = kernel_size;
            weights_shape[3] = kernel_size;

            if (bias)
            {
                biases_shape[0] = 1;
                biases_shape[1] = out_channels;
                biases_shape[2] = 1;
                biases_shape[3] = 1;
            }
            else
            {
                biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
            }
        };
        virtual void Forward() override;

    private:
        int out_channels;
        int kernel_size;
        int stride;
        int padding;
        int dilation;
        bool bias;
    };

    class BatchNorm2d : public Layer
    {
        // torch.nn.BatchNorm2d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None)
    public:
        BatchNorm2d(bool zeroInitWeight = false, const double eps = 1E-5, const double momentum = 0.1)
            : eps(eps), momentum(momentum), zeroInitWeight(zeroInitWeight)
        {
            layerType = LayerType::BatchNorm2d;
        }
        ~BatchNorm2d() {}

        virtual void InitFeatureShape() override
        {
            out_shape = in_shape;
        }
        virtual void InitWeightsShape() override
        {
            // Number of Features is equal to C from an expected input of size (N, C, H, W)
            weights_shape[0] = 1;
            weights_shape[1] = in_shape[1];
            weights_shape[2] = 1;
            weights_shape[3] = 1;

            biases_shape[0] = 1;
            biases_shape[1] = in_shape[1];
            biases_shape[2] = 1;
            biases_shape[3] = 1;
        }
        virtual void Forward() override;

    private:
        double eps;
        double momentum;
        bool zeroInitWeight;
    };

    class InplaceRelu : public Layer
    {
    public:
        // Relu(x) = max(0, x)
        InplaceRelu()
        {
            layerType = LayerType::InplaceRelu;
        }
        ~InplaceRelu() {}

        virtual void InitFeatureShape() override
        {
            out_shape = in_shape;
        }
        virtual void InitWeightsShape() override
        {
            weights_shape[0] = weights_shape[1] = weights_shape[2] = weights_shape[3] = 0;
            biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
        }
        virtual void Forward() override;
    };

    class Pool2d : public Layer
    {
    public:
        Pool2d(const int kernel_size, const int padding, const int stride, PoolType MODE)
            : kernel_size(kernel_size), padding(padding), stride(stride), MODE(MODE)
        {
            layerType = LayerType::Pool2d;
        }
        ~Pool2d() {}

        virtual void InitFeatureShape() override
        {
            out_shape[0] = in_shape[0];
            out_shape[1] = in_shape[1];
            out_shape[2] = (in_shape[2] + 2 * padding - kernel_size) / stride + 1;
            out_shape[3] = (in_shape[3] + 2 * padding - kernel_size) / stride + 1;
        };
        virtual void InitWeightsShape() override
        {
            weights_shape[0] = weights_shape[1] = weights_shape[2] = weights_shape[3] = 0;
            biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
        };
        virtual void Forward() override;

    private:
        int kernel_size;
        int padding;
        int stride;
        PoolType MODE;
    };

    class Residual : public Layer
    {
        // Just an 'add' in the end of BasicBlock (out += identity)
    public:
        Residual(Layer *src0 = nullptr, Layer *src1 = nullptr)
            : src0(src0), src1(src1)
        {
            layerType = LayerType::Residual;
        }
        ~Residual() {}

        virtual void InitFeatureShape() override
        {
            out_shape = in_shape;
        };
        virtual void InitWeightsShape() override
        {
            weights_shape[0] = weights_shape[1] = weights_shape[2] = weights_shape[3] = 0;
            biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
        };
        virtual void Forward() override;

        Layer *src0{nullptr};
        Layer *src1{nullptr};
    };

    class Linear : public Layer
    {
        // torch.nn.functional.linear(input, weight, bias=None)
        // Applies a linear transformation to the incoming data: y = x * A^T + b
    public:
        Linear(const int output_features, bool bias = true)
            : output_features(output_features), bias(bias)
        {
            layerType = LayerType::Linear;
        }
        ~Linear() {}

        virtual void InitFeatureShape() override
        {
            shape4_t old_in_shape(in_shape);
            in_shape[0] = old_in_shape[0];
            in_shape[1] = old_in_shape[1] * old_in_shape[2] * old_in_shape[3];
            in_shape[2] = 1;
            in_shape[3] = 1;

            out_shape[0] = in_shape[0];
            out_shape[1] = output_features;
            out_shape[2] = 1;
            out_shape[3] = 1;
        }
        virtual void InitWeightsShape() override
        {
            input_features = in_shape[1];
            weights_shape[0] = 1;
            weights_shape[1] = 1;
            weights_shape[2] = input_features;
            weights_shape[3] = output_features;

            biases_shape[0] = 1;
            biases_shape[1] = 1;
            biases_shape[2] = output_features;
            biases_shape[3] = 1;
        }
        virtual void Forward() override;

    private:
        int input_features = 0;
        int output_features;
        bool bias;
    };

    class Softmax : public Layer
    {
    public:
        Softmax()
        {
            layerType = LayerType::Softmax;
        }
        ~Softmax() {}

        virtual void InitFeatureShape() override
        {
            out_shape = in_shape;
        }
        virtual void InitWeightsShape() override
        {
            weights_shape[0] = weights_shape[1] = weights_shape[2] = weights_shape[3] = 0;
            biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
        }

        virtual void Forward() override;
    };

    class Split : public Layer
    {
    public:
        Split(Layer *outputLayer1, Layer *outputLayer2)
            : outputLayer1(outputLayer1), outputLayer2(outputLayer2)
        {
            layerType = LayerType::Split;
        }

        ~Split() {}

        virtual void InitFeatureShape() override
        {
            out_shape = in_shape;
        };
        virtual void InitWeightsShape() override
        {
            weights_shape[0] = weights_shape[1] = weights_shape[2] = weights_shape[3] = 0;
            biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
        };
        virtual void Forward() override;

    private:
        Layer *outputLayer1{nullptr};
        Layer *outputLayer2{nullptr};
    };
} // namespace resnet