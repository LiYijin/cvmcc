#include "resnet.h"

#include <cmath>
#include <iostream>
#include <fstream>
#include <limits>

using namespace resnet;

ResNet::ResNet(int batch_size_, int dataset_length_, std::vector<float> src_model_)
{
    int inplanes = 64;
    this->imagenet_classes = 1000;

    this->batch_size = batch_size_;
    this->dataset_length = dataset_length_;
    this->src_model = src_model_;

    Layer *conv1 = new Conv2d(inplanes, 7, false, 2, 3);
    Layer *bn1 = new BatchNorm2d();
    Layer *relu1 = new InplaceRelu();
    Layer *pool1 = new Pool2d(3, 1, 2, PoolType::MAX);

    layerGraph.AddEdge(conv1, bn1);
    layerGraph.AddEdge(bn1, relu1);
    layerGraph.AddEdge(relu1, pool1);

    Layer *layer1 = this->MakeLayer(pool1, 64, 1);
    Layer *layer2 = this->MakeLayer(layer1, 128, 2);
    Layer *layer3 = this->MakeLayer(layer2, 256, 2);
    Layer *layer4 = this->MakeLayer(layer3, 512, 2);

    Layer *finalPool = new Pool2d(7, 0, 1, PoolType::AVG);
    Layer *fc = new Linear(this->imagenet_classes);
    Layer *softmax = new Softmax();

    layerGraph.AddEdge(layer4, finalPool);
    layerGraph.AddEdge(finalPool, fc);
    layerGraph.AddEdge(fc, softmax);

    layerGraph.TopoSort();

    printf("Created ResNet!\n");
}

ResNet::~ResNet()
{
}

Layer *ResNet::MakeLayer(Layer *lastLayer, int planes, int stride)
{
    std::pair<Layer *, Layer *> downsampleLayer{nullptr, nullptr};
    if (stride != 1)
    {
        downsampleLayer = std::make_pair(
            new Conv2d(planes, 1, false, stride),
            new BatchNorm2d());
    }

    Layer *newLayer{nullptr};
    newLayer = this->AddBasicBlock(lastLayer, planes, stride, downsampleLayer);
    newLayer = this->AddBasicBlock(
        newLayer,
        planes, 1, std::pair<Layer *, Layer *>{nullptr, nullptr});

    return newLayer;
}

Layer *ResNet::AddBasicBlock(Layer *lastLayer,
                             int planes, int stride,
                             std::pair<Layer *, Layer *> downsampleLayer)
{

    Layer *conv1 = new Conv2d(planes, 3, false, stride, 1);
    Layer *bn1 = new BatchNorm2d();
    Layer *relu1 = new InplaceRelu();
    Layer *conv2 = new Conv2d(planes, 3, false, 1, 1);
    Layer *bn2 = new BatchNorm2d(true);
    Layer *relu2 = new InplaceRelu();

    Layer *split{nullptr};
    Layer *res{nullptr};

    if (downsampleLayer.first != nullptr)
    {
        split = new Split(conv1, downsampleLayer.first);
        res = new Residual(bn2, downsampleLayer.second);
        layerGraph.AddEdge(split, downsampleLayer.first);
        layerGraph.AddEdge(downsampleLayer.first, downsampleLayer.second);
        layerGraph.AddEdge(downsampleLayer.second, res);
    }
    else
    {
        res = new Residual();
        split = new Split(conv1, res);
        ((Residual *)res)->src0 = bn2;
        ((Residual *)res)->src1 = split;
        layerGraph.AddEdge(split, res);
    }

    layerGraph.AddEdge(lastLayer, split);
    layerGraph.AddEdge(split, conv1);
    layerGraph.AddEdge(conv1, bn1);
    layerGraph.AddEdge(bn1, relu1);
    layerGraph.AddEdge(relu1, conv2);
    layerGraph.AddEdge(conv2, bn2);
    layerGraph.AddEdge(bn2, res);
    layerGraph.AddEdge(res, relu2);

    return relu2;
}

bool ResNet::Initialize(std::vector<float> input_model)
{
    input = input_model;
    shape4_t shape;
    shape[0] = batch_size;
    shape[1] = 3;
    shape[2] = 224;
    shape[3] = 224;

    length_features = shape4_size(shape);

    layerGraph.layers_[0]->in_shape = shape;

    for (auto layer : layerGraph.layers_)
    {
        layer->InitFeatureShape();
        for (auto nextLayer : layerGraph.edgeGraph_[layer])
        {
            nextLayer->in_shape = layer->out_shape;
        }
        int layer_length_feature = shape4_size(layer->out_shape);
        length_features += layer_length_feature;
    }

    int dev;
    CNRT_CHECK(cnrtGetDevice(&dev));
    CNRT_CHECK(cnrtSetDevice(dev));

    std::cout << "Set MLU Device Success: [" << dev << "]" << std::endl;

    d_ptr d_features;
    CNRT_CHECK(cnrtMalloc((void **)&d_features, length_features * sizeof(d_type)));
    std::cout << "length_features = " << length_features << std::endl;

    d_ptr d_ptr_feature = d_features;

    layerGraph.layers_[0]->input = d_ptr_feature;
    int in_length = shape4_size(layerGraph.layers_[0]->in_shape);
    d_ptr_feature += in_length;

    for (auto layer : layerGraph.layers_)
    {
        int out_length = shape4_size(layer->out_shape);

        layer->output = d_ptr_feature;

        for (auto nextLayer : layerGraph.edgeGraph_[layer])
        {
            nextLayer->input = d_ptr_feature;
        }

        d_ptr_feature += out_length;
    }

    bool load_weights = true;
    this->LoadWeights(load_weights);
    return true;
}

void ResNet::LoadWeights(bool load)
{
    int i = 0;
    int length_weights_ = 0, length_biases_ = 0;

    std::vector<int> len_weight(layerGraph.layers_.size(), 0),
        len_bias(layerGraph.layers_.size(), 0);
    for (auto layer : layerGraph.layers_)
    {
        layer->InitWeightsShape();
        len_weight[i] = shape4_size(layer->weights_shape);
        length_weights_ += len_weight[i];
        len_bias[i] = shape4_size(layer->biases_shape);
        length_biases_ += len_bias[i];
        i++;
    }

    length_weights = length_weights_;
    length_biases = length_biases_;

    d_ptr d_weights;
    d_ptr d_biases;

    CNRT_CHECK(cnrtMalloc((void **)&d_weights, length_weights * sizeof(d_type)));
    CNRT_CHECK(cnrtMalloc((void **)&d_biases, length_biases * sizeof(d_type)));

    std::cout << "length_params = " << length_weights + length_biases << std::endl;

    if (load)
    {
        CNRT_CHECK(cnrtMemcpy(d_weights, src_model.data(), length_weights * sizeof(d_type), cnrtMemcpyHostToDev));
        CNRT_CHECK(cnrtMemcpy(d_biases, src_model.data() + length_weights, length_biases * sizeof(d_type), cnrtMemcpyHostToDev));
    }

    d_ptr d_ptr_grad_weights = d_weights;
    d_ptr d_ptr_grad_biases = d_biases;
    i = 0;

    for (auto layer : layerGraph.layers_)
    {
        if (len_weight[i] != 0)
        {
            layer->weights = d_ptr_grad_weights;
            d_ptr_grad_weights += len_weight[i];
            layer->biases = d_ptr_grad_biases;
            d_ptr_grad_biases += len_bias[i];
        }
        i++;
    }
}

void ResNet::Solve()
{
    int batch_count_train = dataset_length / batch_size;
    int input_size = 224 * 224 * 3;

    for (int step = 0; step < batch_count_train; step++)
    {
        CNRT_CHECK(cnrtMemcpy(this->layerGraph.layers_[0]->input, input.data(), input_size * sizeof(d_type), cnrtMemcpyHostToDev));
        for (auto layer : layerGraph.layers_)
        {
            layer->Forward();
        }
    }
}

bool ResNet::Fetch(std::vector<d_type>& output)
{
    auto last_layer = *layerGraph.layers_.rbegin();
    d_ptr output_ = last_layer->output;
    // d_ptr output_raw = new d_type[imagenet_classes];
    CNRT_CHECK(cnrtMemcpy(output.data(), output_, imagenet_classes * sizeof(d_type), cnrtMemcpyDevToHost));
    // softmax_cpu(output_raw, output.data(), imagenet_classes);
    return true;
}

void ResNet::Finalize()
{
    CNRT_CHECK(cnrtFree(d_features));
    CNRT_CHECK(cnrtFree(d_weights));
    CNRT_CHECK(cnrtFree(d_biases));
}