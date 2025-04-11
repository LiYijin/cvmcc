#include "acl/acl.h"
#include "acl/ops/acl_cblas.h"
#include "hacl_rt.h"

#include <cmath>
#include <vector>
#include <memory>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <functional>
#include <fstream>
#include <iostream>
#include <cassert>
#include <algorithm>
#include <iterator>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>


typedef float* d_ptr;
typedef float d_type;

// kernels
const char *add_bias_name = "_Z3addPfS_S_i_blocksize1000";
const char *add_name = "_Z3addPfS_S_i_blocksize512";
const char *batchnorm2d_v5_1_64_3136_name = "_Z14batchnorm2d_v5ILi1ELi64ELi3136EEvPfS0_S0_S0_i_blocksize256";
const char *batchnorm2d_v5_1_64_12544_name = "_Z14batchnorm2d_v5ILi1ELi64ELi12544EEvPfS0_S0_S0_i_blocksize256";
const char *batchnorm2d_v5_1_128_784_name = "_Z14batchnorm2d_v5ILi1ELi128ELi784EEvPfS0_S0_S0_i_blocksize128";
const char *batchnorm2d_v5_1_256_196_name = "_Z14batchnorm2d_v5ILi1ELi256ELi196EEvPfS0_S0_S0_i_blocksize256";
const char *batchnorm2d_v5_1_512_49_name = "_Z14batchnorm2d_v5ILi1ELi512ELi49EEvPfS0_S0_S0_i_blocksize512";
const char *im2colOnDevice_name = "_Z14im2colOnDevicePfS_jiiiiiiiii_blocksize128";
const char *paddingNaive_name = "_Z12paddingNaivePfS_iii_blocksize128";
const char *pooling_v2_avg_name = "_Z10pooling_v2ILi1ELi7ELi0ELi1ELi1ELi512ELi7ELi7EEvPfS0__blocksize128";
const char *pooling_v2_max_name = "_Z10pooling_v2ILi0ELi3ELi1ELi2ELi1ELi64ELi112ELi112EEvPfS0__blocksize128";
const char *relu_25_name = "_Z4reluPfS_i_blocksize25";
const char *relu_49_name = "_Z4reluPfS_i_blocksize49";
const char *relu_98_name = "_Z4reluPfS_i_blocksize98";
const char *relu_196_name = "_Z4reluPfS_i_blocksize196";
const char *relu_784_name = "_Z4reluPfS_i_blocksize784";
const char *split_name = "_Z5splitPfS_S_i_blocksize512";
const char *transposeNaive_name = "_Z14transposeNaivePfS_iii_blocksize128";
const char *softmax_v4_name = "_Z10softmax_v4PfS__blocksize1000";

int device_id = 6;
rtStream_t stream;
d_ptr d_alpha;
d_ptr d_beta;
unsigned num_blocks_per_iter = 32;

#define EXPECT_EQ(a,b) \
do {\
    assert((a == b) && "error.\n");\
} while(0)

void DestoryResource()
{
  bool flag = false;
  rtError_t error = rtStreamDestroy(stream);
  if (error) {
    printf("Destroy stream failed, error=%d\n", error);
  }
  if (aclrtResetDevice(device_id) != ACL_SUCCESS) {
    printf("Reset device %d failed", device_id);
    flag = true;
  }
  error = rtDeviceReset(device_id);
  if (error) {
    printf("rtapi reset device: error=%d\n", error);
  }

  if (aclFinalize() != ACL_SUCCESS) {
    printf("Finalize acl failed\n");
    flag = true;
  }
  if (flag) {
    printf("Destory resource failed\n");
  } else {
    printf("Destory resource success\n");
  }
}

bool InitResource()
{
  // acl.json is dump or profiling config file
  if (aclInit(nullptr) != ACL_SUCCESS) {
    printf("Init acl failed");
    return false;
  }

  if (aclrtSetDevice(device_id) != ACL_SUCCESS) {
    printf("Set device[%d] failed.\n", device_id);
    (void)aclFinalize();
    return false;
  }
  printf("Set device[%d] success\n", device_id);

  std::cout << "current pid is: " << getpid() << std::endl;
  std::cout << "using device: " << device_id << std::endl;

  rtError_t error = rtSetDevice(device_id);
  if (error) {
    printf("set device: error=%d\n", error);
  }

  if (aclopSetModelDir("../op_models") != ACL_SUCCESS) {
    printf("Load single op model failed\n");
    DestoryResource();
    return false;
  }

  rtStreamCreate(&stream, 0);

  return true;
}

char *readBinFile(const char *file_name, uint32_t *fileSize) {
  std::filebuf *pbuf;
  std::ifstream filestr;
  size_t size;
  filestr.open(file_name, std::ios::binary);
  if (!filestr) {
    return (char *) ("cannot open file ");
    return NULL;
  }
  pbuf = filestr.rdbuf();
  size = pbuf->pubseekoff(0, std::ios::end, std::ios::in);
  pbuf->pubseekpos(0, std::ios::in);
  char *buffer = new char[size]; //(char *) malloc(size);
  if (NULL == buffer) {
    return (char *) ("cannot malloc buffer size");
    return NULL;
  }
  pbuf->sgetn(buffer, size);
  *fileSize = size;
  filestr.close();
  return buffer;
}

std::string RegisterBinaryKernel(const char *func_name, void *binHandle){
  rtError_t rtRet = rtFunctionRegister(binHandle, func_name, func_name, (void *)func_name, 0);
  if (rtRet != RT_ERROR_NONE){
    printf("rtFunctionRegister failed!\n");
    exit(-1);
  }
  return "true";
}

void registerKernels() {
  rtDevBinary_t binary;
  void *binHandle = NULL;
  uint32_t bufferSize = 0;
  char *buffer = readBinFile("resnet.o", &bufferSize);
  if (NULL == buffer){
    printf("readBinFile failed\n");
    exit(-1);
  }
  std::cout<< bufferSize << std::endl;
  binary.data = buffer;
  binary.length = bufferSize;
  binary.magic = RT_DEV_BINARY_MAGIC_ELF;
  binary.version = 0;
  
  rtError_t rtRet = rtDevBinaryRegister(&binary, &binHandle);
  if (rtRet != RT_ERROR_NONE){
    printf("rtDevBinaryRegister failed!\n");
    exit(-1);
  }

  std::string ret = RegisterBinaryKernel(add_bias_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel add_bias Failed!\n");
    exit(-1);
  }

  ret = RegisterBinaryKernel(add_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel add Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(batchnorm2d_v5_1_64_3136_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel batchnorm2d_v5_1_64_3136 Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(batchnorm2d_v5_1_64_12544_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel batchnorm2d_v5_1_64_12544 Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(batchnorm2d_v5_1_128_784_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel batchnorm2d_v5_1_128_784 Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(batchnorm2d_v5_1_256_196_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel batchnorm2d_v5_1_256_196 Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(batchnorm2d_v5_1_512_49_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel buffer_batchnorm2d_v5_1_512_49 Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(im2colOnDevice_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel im2colOnDevice Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(paddingNaive_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel paddingNaive Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(pooling_v2_avg_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel pooling_v2_avg Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(pooling_v2_max_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel pooling_v2_max Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(relu_25_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel relu_25 Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(relu_49_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel relu_49 Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(relu_98_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel relu_98 Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(relu_196_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel relu_196 Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(relu_784_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel relu_784 Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(split_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel split Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(transposeNaive_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel transposeNaive Failed!\n");
    return;
  }

  ret = RegisterBinaryKernel(softmax_v4_name, binHandle);
  if (ret != "true") {
    printf("RegisterBinaryKernel softmax_v4 Failed!\n");
    return;
  }
}

// kernel.h
enum class PoolType {
    MAX,
    AVERAGE,
};

// parameter structures
#pragma pack(push, 1)

// conv
struct im2colParam {
    d_ptr matAc;
    d_ptr matA;
    unsigned int n;
    int radiusF;
    int countF;
    int L;
    int M;
    int H;
    int W;
    int K;
    int C;
    int S;
};

struct transposeParam {
    d_ptr A;
    d_ptr B;
    int M;
    int N;
    int offset;
};

struct paddingParam {
    d_ptr A;
    d_ptr B;
    int H;
    int W;
    int P;
    //float a;
};

// batchnorm2d
struct Batchnorm2DParam {
    d_ptr in;
    d_ptr out;
    d_ptr weight;
    d_ptr bias;
    int offset;
};

// activation
struct ActivationParam {
    d_ptr in;
    d_ptr out;
    int size;
};

// pooling
struct PoolingParam {
    d_ptr in;
    d_ptr out;
};

// split
struct SplitParam {
    d_ptr in;
    d_ptr out1;
    d_ptr out2;
    int n;
};

// vector add
struct AddParam {
    d_ptr in1;
    d_ptr in2;
    d_ptr out;
    int n;
};

// softmax
struct SoftmaxParam {
    d_ptr in;
    d_ptr out;
};

struct SoftmaxKernel0Param {
    d_ptr in;
    d_ptr maxelem;
};

struct SoftmaxKernel1Param {
    d_ptr in;
    d_ptr maxelem;
    d_ptr expsum;
};

struct SoftmaxKernel2Param {
    d_ptr out;
    d_ptr in;
    d_ptr maxelem;
    d_ptr expsum;
};

#pragma pack(pop)

// Layer.h
typedef std::array<int, 4> shape4_t;

inline static int shape4_size(const shape4_t &shape_) {
    return shape_[0] * shape_[1] * shape_[2] * shape_[3];
}

inline static std::string shape4_toString(const shape4_t &shape_) {
    std::stringstream ss;
    ss << shape_[0] << "*" << shape_[1] << "*" << shape_[2] << "*" << shape_[3];
    return ss.str();
}

#define BLOCK_X 128

void launch_relu(uint32_t gridx, uint32_t blockx, ActivationParam param) {
  rtError_t error;
  uint32_t repeat_time = (gridx + num_blocks_per_iter - 1) / num_blocks_per_iter;
  ActivationParam tmp_param;
  for (uint32_t repeat = 0; repeat < repeat_time; ++repeat) {
    tmp_param = param;
    tmp_param.in += repeat * num_blocks_per_iter * blockx;
    tmp_param.out += repeat * num_blocks_per_iter * blockx;
    switch(blockx) {
      case 25:
        error = rtKernelLaunch((void *)relu_25_name, num_blocks_per_iter, (void *)(&tmp_param),
                                sizeof(tmp_param), NULL, stream);
        break;
      case 49:
        error = rtKernelLaunch((void *)relu_49_name, num_blocks_per_iter, (void *)(&tmp_param),
                                sizeof(tmp_param), NULL, stream);
        break;
      case 98:
        error = rtKernelLaunch((void *)relu_98_name, num_blocks_per_iter, (void *)(&tmp_param),
                                sizeof(tmp_param), NULL, stream);
        break;
      case 196:
        error = rtKernelLaunch((void *)relu_196_name, num_blocks_per_iter, (void *)(&tmp_param),
                                sizeof(tmp_param), NULL, stream);
        break;
      case 784:
        error = rtKernelLaunch((void *)relu_784_name, num_blocks_per_iter, (void *)(&tmp_param),
                                sizeof(tmp_param), NULL, stream);
        break;
      default:
        printf("unsupported relu kernel for blocksize: %d\n", blockx);
    }
    if(error != RT_ERROR_NONE) {
      printf("launch_relu() rtKernelLaunch failed, the error code: %X\n", error);
    }
    EXPECT_EQ(error, RT_ERROR_NONE);
  }

  error = rtStreamSynchronize(stream);
  EXPECT_EQ(error, RT_ERROR_NONE);
}

void launch_batchnorm2d(const shape4_t &in_shape, Batchnorm2DParam param) {
  int data_size = shape4_size(in_shape);
  assert(data_size % BLOCK_X == 0);
  assert(in_shape[0] == 1);
  assert(in_shape[2] == in_shape[3]);
  rtError_t error;
  const char *func = nullptr;
  uint32_t gridsize, blocksize, repeat_time;
  switch (in_shape[1]) {
    case 64:
      if (in_shape[2] == 112) {
        func = batchnorm2d_v5_1_64_12544_name;
        blocksize = 256;
        gridsize = 3136;
      }
      else if (in_shape[2] == 56) {
        func = batchnorm2d_v5_1_64_3136_name;
        blocksize = 256;
        gridsize = 784;
      }
      else goto bnv5_template_fail;
      break;
    case 128:
      if (in_shape[2] == 28) {
        func = batchnorm2d_v5_1_128_784_name;
        blocksize = 128;
        gridsize = 784;
      }
      else goto bnv5_template_fail;
      break;
    case 256:
      if (in_shape[2] == 14) {
        func = batchnorm2d_v5_1_256_196_name;
        blocksize = 256;
        gridsize = 196;
      }
      else goto bnv5_template_fail;
      break;
    case 512:
      if (in_shape[2] == 7) {
        func = batchnorm2d_v5_1_512_49_name;
        blocksize = 512;
        gridsize = 49;
      }
      else goto bnv5_template_fail;
      break;
    default: goto bnv5_template_fail;
  }
  repeat_time = (gridsize + num_blocks_per_iter - 1) / num_blocks_per_iter;
  for (uint32_t repeat = 0; repeat < repeat_time; ++repeat) {
    Batchnorm2DParam tmp_param = param;
    tmp_param.offset += repeat * num_blocks_per_iter * blocksize;
    error = rtKernelLaunch((void *)func, num_blocks_per_iter, (void *)&tmp_param, sizeof(tmp_param), NULL, stream);
    if(error != RT_ERROR_NONE) {
      printf("launch_batchnorm2d() rtKernelLaunch failed, the error code: %X\n", error);
    }
    EXPECT_EQ(error, RT_ERROR_NONE);
  }

  error = rtStreamSynchronize(stream);
  EXPECT_EQ(error, RT_ERROR_NONE);
  return;
bnv5_template_fail:
  std::cout << "unsupported bn shape: " << shape4_toString(in_shape) << std::endl;
  return;
}

void launch_padding(uint32_t gridx, paddingParam param) {
  rtError_t error = rtKernelLaunch((void *)paddingNaive_name, gridx, (void *)(&param),
                                    sizeof(param), NULL, stream);
  if(error != RT_ERROR_NONE) {
    printf("launch_padding() rtKernelLaunch failed, the error code: %X\n", error);
  }
  EXPECT_EQ(error, RT_ERROR_NONE);

  error = rtStreamSynchronize(stream);
  EXPECT_EQ(error, RT_ERROR_NONE);
}

void launch_im2col(uint32_t gridx, im2colParam param) {
  rtError_t error = rtKernelLaunch((void *)im2colOnDevice_name, gridx, (void *)(&param),
                                    sizeof(param), NULL, stream);
  if(error != RT_ERROR_NONE) {
    printf("launch_im2col() rtKernelLaunch failed, the error code: %X\n", error);
  }
  EXPECT_EQ(error, RT_ERROR_NONE);

  error = rtStreamSynchronize(stream);
  EXPECT_EQ(error, RT_ERROR_NONE);
}

void launch_transpose(uint32_t gridx, transposeParam param) {
  uint32_t repeat_time = (gridx + num_blocks_per_iter - 1) / num_blocks_per_iter;
  rtError_t error;
  for (uint32_t repeat = 0; repeat < repeat_time; ++repeat) {
    transposeParam tmp_param = param;
    tmp_param.offset = repeat * num_blocks_per_iter * 128; // blocksize: 128
    error = rtKernelLaunch((void *)transposeNaive_name, num_blocks_per_iter, (void *)(&tmp_param),
                            sizeof(tmp_param), NULL, stream);
    if(error != RT_ERROR_NONE) {
      printf("launch_transpose() rtKernelLaunch failed, the error code: %X\n", error);
    }
    EXPECT_EQ(error, RT_ERROR_NONE);
  }

  error = rtStreamSynchronize(stream);
  EXPECT_EQ(error, RT_ERROR_NONE);
}

void launch_pooling(int pool_type, PoolingParam param) {
  rtError_t error;
  if (pool_type == (int)PoolType::MAX) {
    error = rtKernelLaunch((void *)pooling_v2_max_name, 1568, (void *)(&param),
                            sizeof(param), NULL, stream);
  } else {
    error = rtKernelLaunch((void *)pooling_v2_avg_name, 4, (void *)(&param),
                            sizeof(param), NULL, stream);
  }
  if(error != RT_ERROR_NONE) {
    printf("launch_pooling() rtKernelLaunch failed, the error code: %X\n", error);
  }
  EXPECT_EQ(error, RT_ERROR_NONE);

  error = rtStreamSynchronize(stream);
  EXPECT_EQ(error, RT_ERROR_NONE);
}

void launch_softmax(uint32_t gridx, SoftmaxParam param) {
  rtError_t error = rtKernelLaunch((void *)softmax_v4_name, gridx, (void *)(&param),
                                    sizeof(param), NULL, stream);
  if(error != RT_ERROR_NONE) {
    printf("launch_softmax() rtKernelLaunch failed, the error code: %X\n", error);
  }
  EXPECT_EQ(error, RT_ERROR_NONE);

  error = rtStreamSynchronize(stream);
  EXPECT_EQ(error, RT_ERROR_NONE);
}

void launch_add_bias(uint32_t gridx, AddParam param) {
  rtError_t error = rtKernelLaunch((void *)add_bias_name, gridx, (void *)(&param),
                                    sizeof(param), NULL, stream);
  if(error != RT_ERROR_NONE) {
    printf("launch_add_bias() rtKernelLaunch failed, the error code: %X\n", error);
  }
  EXPECT_EQ(error, RT_ERROR_NONE);

  error = rtStreamSynchronize(stream);
  EXPECT_EQ(error, RT_ERROR_NONE);
}

void launch_add(uint32_t gridx, AddParam param) {
  rtError_t error = rtKernelLaunch((void *)add_name, gridx, (void *)(&param),
                                    sizeof(param), NULL, stream);
  if(error != RT_ERROR_NONE) {
    printf("launch_add() rtKernelLaunch failed, the error code: %X\n", error);
  }
  EXPECT_EQ(error, RT_ERROR_NONE);

  error = rtStreamSynchronize(stream);
  EXPECT_EQ(error, RT_ERROR_NONE);
}

void launch_split(uint32_t gridx, SplitParam param) {
  rtError_t error = rtKernelLaunch((void *)split_name, gridx, (void *)(&param),
                                    sizeof(param), NULL, stream);
  if(error != RT_ERROR_NONE) {
    printf("launch_split() rtKernelLaunch failed, the error code: %X\n", error);
  }
  EXPECT_EQ(error, RT_ERROR_NONE);

  error = rtStreamSynchronize(stream);
  EXPECT_EQ(error, RT_ERROR_NONE);
}

void gemm(int M, int N, int K, d_ptr matrix_a, d_ptr matrix_b, d_ptr matrix_c, d_ptr alpha, d_ptr beta) {
  // Create stream
  aclrtStream stream = nullptr;
  if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
      printf("Create stream failed");
      return;
  }

  // Launch kernel
  if (aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N, M, N, K,
                    d_alpha, matrix_a, -1, ACL_FLOAT, matrix_b, -1, ACL_FLOAT,
                    d_beta, matrix_c, -1, ACL_FLOAT, ACL_COMPUTE_HIGH_PRECISION,
                    stream) != ACL_SUCCESS) {
      printf("Launch Gemm kernel failed");
      (void)aclrtDestroyStream(stream);
      return;
  }

  // Synchronize stream
  if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
      printf("Synchronize stream failed");
      (void)aclrtDestroyStream(stream);
      return;
  }

  // release resources
  (void)aclrtDestroyStream(stream);
}


// #define PROFILE_RESNET

double layer_total_ms;

double Profile(const std::string &name, std::function<void()> fn) {
#ifdef PROFILE_RESNET
    // warm up
    int t_warm = 1000;
    double t_mean = 0;
    int t_repeat = 10000;

    for (int i = 0; i < t_warm; i++) {
        fn();
    }
    
    rtEvent_t cu_stt, cu_end;
    rtEventCreate(&cu_stt);
    rtEventCreate(&cu_end);
    rtEventRecord(cu_stt);
    for (int i = 0; i < t_repeat; i++) {
        fn();
    }
    rtEventRecord(cu_end);
    rtEventSynchronize(cu_stt);
    rtEventSynchronize(cu_end);
    float elapsed_ms = 0;
    rtEventElapsedTime(&elapsed_ms, cu_stt, cu_end);
    t_mean = (double) elapsed_ms / t_repeat;
    std::cout << "[profile] " << name << ": " 
        << "mean=" << t_mean << "ms"
        << std::endl;
    layer_total_ms += t_mean;
    return t_mean;
#else
    fn();
    return 0.0;
#endif
}

enum class LayerType {
    Conv2D,
    Batchnorm2D,
    Activation,
    InplaceReLU,
    Residual,
    Split,
    Pooling,
    Fully_connected,
    Softmax
};

class Layer {
   public:
    Layer(){};
    virtual ~Layer(){};

    std::string GetName() const { return name_; }
    std::string Describe() const { return name_ + ":"
        + " weights " + shape4_toString(weights_shape_) 
        + " biases " + shape4_toString(biases_shape_) 
        + " input " + shape4_toString(in_shape_) 
        + " output " + shape4_toString(out_shape_); }
    void SetName(std::string const &name_in) { name_ = name_in; }
    d_ptr GetInput() { return input_; }
    d_ptr GetOutput() { return output_; }
    LayerType GetLayerType() { return layerType_; };
    
    virtual void InitFeatureShape() = 0;
    virtual void InitWeightsShape() = 0;
    
    virtual void Forward() = 0;

    shape4_t in_shape_, out_shape_, weights_shape_, biases_shape_;

    d_ptr input_; 
    d_ptr output_;

    d_ptr weights_;
    d_ptr biases_; 

    LayerType layerType_;

   private:
    std::string name_;
};

class LayerGraph {
   public:
    LayerGraph() {};
    void AddEdge(Layer *from, Layer *to);
    void TopoSort();

    std::vector<Layer *> layers_;  // In reversed inverse-topological
    std::set<Layer *> layerCollection_;
    std::map<Layer *, std::vector<Layer *>> edgeGraph_, invEdgeGraph_;
};

void LayerGraph::AddEdge(Layer *from, Layer *to) {
    layerCollection_.insert(from);
    layerCollection_.insert(to);
    edgeGraph_[from].emplace_back(to);
    invEdgeGraph_[to].emplace_back(from);
}

void LayerGraph::TopoSort() {
    assert(invEdgeGraph_.size() > 0);
    std::queue<Layer *> que;
    std::map<Layer *, int> indegrees;
    std::vector<Layer *>().swap(layers_);  // clear layers_

    for (auto node : layerCollection_) {
        indegrees[node] = 0;
    }

    for (auto edgeSet : invEdgeGraph_) {
        for (auto node : edgeSet.second) {
            indegrees[node]++;
        }
    }

    for (auto node : layerCollection_) {
        if (indegrees[node] == 0) {
            que.push(node);
        }
    }

    while (!que.empty()) {
        Layer *srcNode = que.front();
        layers_.emplace_back(srcNode);
        que.pop();
        for (auto dstNode : invEdgeGraph_[srcNode]) {
            int ind = --indegrees[dstNode];
            if (ind == 0) {
                que.push(dstNode);
            }
        }
    }

    std::reverse(layers_.begin(), layers_.end());
    // for (auto layer : layers_) {
    //     std::std::cout << layer->GetName() << "\n";
    // }
}

class Conv2D : public Layer {
   public:
    Conv2D( std::string const &name, int const out_channels, 
            int const kernel_size, bool useBias, int const stride = 1, 
            int const padding = 0, int const dilation = 1) 
        : out_channels_(out_channels), kernel_size_(kernel_size), 
          stride_(stride), padding_(padding), 
          dilation_(dilation), useBias_(useBias) {

        SetName(name);
        layerType_ = LayerType::Conv2D;
    };

    ~Conv2D() {}

    virtual void InitFeatureShape() override {
        out_shape_[0] = in_shape_[0];
        out_shape_[1] = out_channels_;
        out_shape_[2] = (in_shape_[2] + 2 * padding_ - kernel_size_) / stride_ + 1;
        out_shape_[3] = (in_shape_[3] + 2 * padding_ - kernel_size_) / stride_ + 1;
    };
    virtual void InitWeightsShape() override {
        weights_shape_[0] = out_channels_;
        weights_shape_[1] = in_shape_[1];
        weights_shape_[2] = kernel_size_;
        weights_shape_[3] = kernel_size_;

        if (useBias_) {
            biases_shape_[0] = 1;
            biases_shape_[1] = out_channels_;
            biases_shape_[2] = 1;
            biases_shape_[3] = 1;
        } else {
            biases_shape_[0] = biases_shape_[1] = biases_shape_[2] = biases_shape_[3] = 0;
        }
    };

    virtual void Forward() override;

   private:
    int out_channels_;
    int kernel_size_;
    int stride_;
    int padding_;
    int dilation_;
    bool useBias_;
};

class Batchnorm2D : public Layer {
   public:
    Batchnorm2D(std::string const &name, bool zeroInitWeight = false,
                const double exponentialAverageFactor = 0.1,
                const double epsilon = 1E-5)
        : zeroInitWeight_(zeroInitWeight),
          exponentialAverageFactor_(exponentialAverageFactor),
          epsilon_(epsilon) {
        SetName(name);
        layerType_ = LayerType::Batchnorm2D;
    };

    ~Batchnorm2D() {}
    virtual void InitFeatureShape() override {
        out_shape_ = in_shape_; 
    };
    virtual void InitWeightsShape() override {
        weights_shape_[0] = 1;
        weights_shape_[1] = in_shape_[1];
        weights_shape_[2] = 1;
        weights_shape_[3] = 1;

        biases_shape_[0] = 1;
        biases_shape_[1] = in_shape_[1];
        biases_shape_[2] = 1;
        biases_shape_[3] = 1;
    };
    virtual void Forward() override;
   private:
    bool zeroInitWeight_;
    double exponentialAverageFactor_;
    double epsilon_;
};

class Activation : public Layer {
   public:
    Activation(std::string const &name,
               float const coef = 0.f) {
        SetName(name);
        layerType_ = LayerType::Activation;
    }

    ~Activation() {};

    virtual void InitFeatureShape() override {
        out_shape_ = in_shape_;
    };
    virtual void InitWeightsShape() override {
        weights_shape_[0] = weights_shape_[1] = weights_shape_[2] = weights_shape_[3] = 0;
        biases_shape_[0] = biases_shape_[1] = biases_shape_[2] = biases_shape_[3] = 0;
    };
    virtual void Forward() override;
};

class Pooling : public Layer {
   public:
    Pooling(std::string const &name, int const kernel_size, int const padding,
            int const stride, PoolType mode)
        : kernel_size_(kernel_size),
          padding_(padding),
          stride_(stride),
          mode_(mode) {
        SetName(name);
        layerType_ = LayerType::Pooling;
    }
    ~Pooling() {};

    virtual void InitFeatureShape() override {
        out_shape_[0] = in_shape_[0];
        out_shape_[1] = in_shape_[1];
        out_shape_[2] = (in_shape_[2] + 2 * padding_ - kernel_size_) / stride_ + 1;
        out_shape_[3] = (in_shape_[3] + 2 * padding_ - kernel_size_) / stride_ + 1;
    };
    virtual void InitWeightsShape() override {
        weights_shape_[0] = weights_shape_[1] = weights_shape_[2] = weights_shape_[3] = 0;
        biases_shape_[0] = biases_shape_[1] = biases_shape_[2] = biases_shape_[3] = 0;
    };
    virtual void Forward() override;

   private:
    int kernel_size_;
    int padding_;
    int stride_;
    PoolType mode_;
    std::array<int, 4> output_shape_;
};

class Residual : public Layer {
   public:
    Residual(std::string const &name, Layer *inputLayer1 = nullptr,
             Layer *inputLayer2 = nullptr)
        : inputLayer1_(inputLayer1), inputLayer2_(inputLayer2) {
        SetName(name);
        layerType_ = LayerType::Residual;
    }

    ~Residual() {}

    virtual void InitFeatureShape() override {
        out_shape_ = in_shape_; 
    };
    virtual void InitWeightsShape() override {
        weights_shape_[0] = weights_shape_[1] = weights_shape_[2] = weights_shape_[3] = 0;
        biases_shape_[0] = biases_shape_[1] = biases_shape_[2] = biases_shape_[3] = 0;
    };
    virtual void Forward() override;

    Layer *inputLayer1_{nullptr};
    Layer *inputLayer2_{nullptr};

   private:
    std::array<int, 4> output_shape_;
};

class Split : public Layer {
   public:
    Split(std::string const &name, Layer *outputLayer1, Layer *outputLayer2)
        : outputLayer1_(outputLayer1), outputLayer2_(outputLayer2) {
        SetName(name);
        layerType_ = LayerType::Split;
    }

    ~Split() {}

    virtual void InitFeatureShape() override {
        out_shape_ = in_shape_; 
    };
    virtual void InitWeightsShape() override {
        weights_shape_[0] = weights_shape_[1] = weights_shape_[2] = weights_shape_[3] = 0;
        biases_shape_[0] = biases_shape_[1] = biases_shape_[2] = biases_shape_[3] = 0;
    };
    virtual void Forward() override;

   private:
    Layer *outputLayer1_{nullptr};
    Layer *outputLayer2_{nullptr};

    std::array<int, 4> output_shape_;
};

class Fully_connected : public Layer {
   public:
    Fully_connected(std::string const &name, int const output_size,
                    bool useBias = true)
        : useBias_(useBias) {
        SetName(name);
        layerType_ = LayerType::Fully_connected;
        output_shape_ = output_size;
    }

    ~Fully_connected() {}

    virtual void InitFeatureShape() override {
        std::array<int, 4> old_in_shape(in_shape_);
        in_shape_[0] = old_in_shape[0];
        in_shape_[1] = old_in_shape[1] * old_in_shape[2] * old_in_shape[3];
        in_shape_[2] = 1;
        in_shape_[3] = 1;

        out_shape_[0] = in_shape_[0];
        out_shape_[1] = output_shape_;
        out_shape_[2] = 1;
        out_shape_[3] = 1;
    };
    virtual void InitWeightsShape() override {
        input_shape_ = in_shape_[1];
        weights_shape_[0] = 1;
        weights_shape_[1] = 1;
        weights_shape_[2] = input_shape_;
        weights_shape_[3] = output_shape_;

        biases_shape_[0] = 1;
        biases_shape_[1] = 1;
        biases_shape_[2] = output_shape_;
        biases_shape_[3] = 1;
    };
    virtual void Forward() override;

   private:
    int input_shape_ = 0;
    int output_shape_ = 0;
    bool useBias_;

    d_ptr d_one_vec;
};

class Softmax : public Layer {
   public:
    Softmax(std::string name) {
        SetName(name);
        layerType_ = LayerType::Softmax;
    }
    ~Softmax() {}

    virtual void InitFeatureShape() override {
        out_shape_ = in_shape_; 
    }
    virtual void InitWeightsShape() override {
        weights_shape_[0] = weights_shape_[1] = weights_shape_[2] = weights_shape_[3] = 0;
        biases_shape_[0] = biases_shape_[1] = biases_shape_[2] = biases_shape_[3] = 0;
    }
    virtual void Forward() override;
};

// Layer.cc

void Conv2D::Forward() {
    // int grid_x = 1;
    int block_x = BLOCK_X;
    
    const int H = in_shape_[2], W = in_shape_[3], C = in_shape_[1];
    const int K = kernel_size_, CO = out_channels_, S = stride_, P = padding_;
    
    const int countAPadding = (H+2*P)*(W+2*P)*C;
    const int radiusF = (K - 1) / 2;
    const int countF = K*K * C;
    const int totalF = K*K * C*CO;
    
    const int L = (H - K + 2 * P) / S + 1;
    const int M = (W - K + 2 * P) / S + 1;
    const int countRet = L * M * CO;
    
    const int countAKnum = L * M ;
    const int countAc = countAKnum * countF;

    // PREPARE DATA
    d_ptr input_padding;
    d_ptr input_col;
    d_ptr filter_trans;
    d_ptr output_col;
    rtError_t error = rtMalloc((void **)&input_padding, sizeof(d_type) * countAPadding, RT_MEMORY_HBM);
    EXPECT_EQ(error, RT_ERROR_NONE);
    error = rtMalloc((void **)&input_col, sizeof(d_type) * countAc, RT_MEMORY_HBM);
    EXPECT_EQ(error, RT_ERROR_NONE);
    error = rtMalloc((void **)&filter_trans, sizeof(d_type) * totalF, RT_MEMORY_HBM);
    EXPECT_EQ(error, RT_ERROR_NONE);
    error = rtMalloc((void **)&output_col, sizeof(d_type) * countRet, RT_MEMORY_HBM);
    EXPECT_EQ(error, RT_ERROR_NONE);

    // padding
    if (P > 0) {
        int sizeA_perC = H * W ;
        int sizeAP_perC = (H+2*P) * (W+2*P);
        unsigned int grid_x_padding = sizeAP_perC / block_x + 1;
        Profile(GetName() + "-padding-cuda", [&] {
            for (int i = 0; i < C; i++) {
                paddingParam conv_padding_params = {
                    input_ + i * sizeA_perC, input_padding + i * sizeAP_perC, H, W, P
                };
                launch_padding(grid_x_padding, conv_padding_params);
            }
        });
    }
    // im2col
    const unsigned int KERNELS_NUM = L * M * C;
    // unsigned int grid_x_im2col = KERNELS_NUM / block_x + 1;
    unsigned int grid_x_im2col = num_blocks_per_iter;
    if (P == 0) {
        im2colParam conv_im2col_params = {
            input_col, input_, KERNELS_NUM, radiusF, countF, L, M, H, W, K, C, S,
        };
        Profile(GetName() + "-im2colP0-cuda", [&] {
          launch_im2col(grid_x_im2col, conv_im2col_params);
        });
    } else {
        im2colParam conv_im2col_params = {
            input_col, input_padding, KERNELS_NUM, radiusF, countF, L, M, H+2*P, W+2*P, K, C, S,
        }; 
        Profile(GetName() + "-im2col2P1-cuda", [&] {
          launch_im2col(grid_x_im2col, conv_im2col_params);
        });
    }

    // fillter trans
    unsigned int grid_x_trans_fillter = CO*K*K*C / block_x + 1;
    transposeParam conv_trans_params = {
        weights_, filter_trans, CO, K*K*C, 0
    };
    launch_transpose(grid_x_trans_fillter, conv_trans_params);

    int ge_m = countAKnum; 
    int ge_n = CO;
    int ge_k = K * K * C;
    gemm(ge_m, ge_n, ge_k, input_col, filter_trans, output_col, d_alpha, d_beta);
    
    // output trans
    unsigned int grid_x_trans_out = countAKnum * CO / block_x + 1;
    transposeParam conv_trans2_params = {
        output_col, output_, countAKnum, CO, 0
    };
    Profile(GetName() + "-transpose-2-cuda", [&] {
      launch_transpose(grid_x_trans_out, conv_trans2_params);
    });

    rtFree(input_padding);
    rtFree(input_col);
    rtFree(filter_trans);
    rtFree(output_col);
}

void Batchnorm2D::Forward() {
    Batchnorm2DParam param = {
        .in = this->input_, 
        .out = this->output_,
        .weight = this->weights_, 
        .bias = this->biases_,
        0
    };

    Profile(GetName() + "-cuda", [&] {
      launch_batchnorm2d(this->in_shape_, param);
    });
}

void Activation::Forward() {
    int data_size = in_shape_[0] * in_shape_[1] * in_shape_[2] * in_shape_[3];
    const int grid_x = 1024;
    const int block_x = data_size / grid_x + !!(data_size % grid_x);

    ActivationParam param = {.in = this->input_, .out = this->output_, .size = data_size};
    Profile(GetName() + "-cuda", [&] {
      launch_relu(grid_x, block_x, param);
    });
}

void Pooling::Forward() {
    PoolingParam param = {
        .in = input_,
        .out = output_,
    };

    Profile(GetName() + "-cuda", [&] {
      launch_pooling((int)this->mode_, param);
    });
}

void Fully_connected::Forward() {
    const int IN_SHAPE = 512;
    const int OUT_SHAPE = 1000;
    const int FC_N = 1;
    int output_size = this->output_shape_;
    int m = this->output_shape_;
    AddParam add_bias_param = {
        .in1 = this->output_,
        .in2 = this->biases_,
        .out = this->output_,
        .n = m,
    };

    Profile(GetName() + "-cuda", [&] {
      gemm(OUT_SHAPE, FC_N, IN_SHAPE, this->weights_, this->input_, this->output_, d_alpha, d_beta);
      launch_add_bias(1, add_bias_param);
    });
}

void Softmax::Forward() {
    int classes = 1000;
    SoftmaxParam params = {
        .in = input_, .out = output_
    };

    Profile(GetName() + "-cuda", [&] {
      launch_softmax(1, params);
    });
}

void Residual::Forward() {
    int size = in_shape_[0] * in_shape_[1] * in_shape_[2] * in_shape_[3];
    const int block_x = 512;
    const int grid_x = size / block_x + !!(size % block_x);
    AddParam param = {
        .in1 = inputLayer1_->output_,
        .in2 = inputLayer2_->output_,
        .out = output_,
        .n = size,
    };
    launch_add(grid_x, param);
}

void Split::Forward() {
    int size = in_shape_[0] * in_shape_[1] * in_shape_[2] * in_shape_[3];
    const int block_x = 512;
    const int grid_x = size / block_x + !!(size % block_x);
    SplitParam param = {
        .in = input_,
        .out1 = outputLayer1_->input_,
        .out2 = outputLayer2_->input_,
        .n = size,
    };
    launch_split(grid_x, param);
}

// resnet.h
enum class ResNetType {
    ResNet18,
    ResNet34,
    ResNet50,
};

enum class ResNetBlockType {
    BASIC_BLOCK,
    BOOTLENECK,
};

class ResNet {
  public:
    ResNet(ResNetType type, int batch_size, int dataset_length, std::vector<d_type> src_model);
    ~ResNet();

    bool Initialize(std::vector<d_type> input);
    void Solve();
    bool Fetch(std::vector<d_type> &output);
    void Finalize();

    void LoadWeights(bool load = false);
    Layer *AddBasicBlock(std::string blockName, Layer *lastLayer, int planes,
                         int stride = 1,
                         std::pair<Layer *, Layer *> downsampleLayer =
                             std::pair<Layer *, Layer *>{nullptr, nullptr});
    Layer *MakeLayer(std::string layerName, Layer *lastLayer, int planes, int stride);

  private:
    d_ptr d_features_;
    d_ptr d_weights_;
    d_ptr d_biases_;
    int dataset_length_;
    int batch_size_;
    int imagenet_classes_;
    ResNetType type_;
    size_t length_weights_{}, length_biases_{}, length_features_{};
    LayerGraph layerGraph_;
    ResNetBlockType blockType_;
    std::vector<d_type> src_model_;
    std::vector<d_type> input_;
};

// resnet.cc
std::unique_ptr<ResNet> CreateResNet(std::vector<d_type> src_model) {
    return (std::unique_ptr<ResNet>(
        new ResNet(ResNetType::ResNet18, 1, 1, src_model)));
}

ResNet::ResNet(ResNetType type, int batch_size, int dataset_length, std::vector<d_type> src_model) {
    InitResource();
    registerKernels();
    type_ = type;
    batch_size_ = batch_size;
    dataset_length_ = dataset_length;
    src_model_ = src_model;
    int inplanes = 64;
    this->imagenet_classes_ = 1000;
    if (type_ == ResNetType::ResNet18) {
        blockType_ = ResNetBlockType::BASIC_BLOCK;
        // make layer, add layer
        Layer *conv1 = new Conv2D("conv1", inplanes, 7, false, 2, 3);
        Layer *bn1 = new Batchnorm2D("bn1");
        Layer *relu1 = new Activation("relu1");
        Layer *pool1 = new Pooling("pool1", 3, 1, 2, PoolType::MAX);

        layerGraph_.AddEdge(conv1, bn1);
        layerGraph_.AddEdge(bn1, relu1);
        layerGraph_.AddEdge(relu1, pool1);

        Layer *layer1 = this->MakeLayer("layer1-", pool1, 64, 1);
        Layer *layer2 = this->MakeLayer("layer2-", layer1, 128, 2);
        Layer *layer3 = this->MakeLayer("layer3-", layer2, 256, 2);
        Layer *layer4 = this->MakeLayer("layer4-", layer3, 512, 2);

        Layer *finalPool = new Pooling("finalPool", 7, 0, 1, PoolType::AVERAGE);
        Layer *fc = new Fully_connected("fc", this->imagenet_classes_);
        Layer *softmax = new Softmax("softmax");

        layerGraph_.AddEdge(layer4, finalPool);
        layerGraph_.AddEdge(finalPool, fc);
        layerGraph_.AddEdge(fc, softmax);

        layerGraph_.TopoSort();
    } else {
        std::cout << "\n[Error] Only support ResNet18. \n";
    }
}

ResNet::~ResNet() {
}

Layer *ResNet::MakeLayer(std::string layerName, Layer *lastLayer, int planes, int stride) {
    std::pair<Layer *, Layer *> downsampleLayer{nullptr, nullptr};
    if (stride != 1) {
        downsampleLayer = std::make_pair(
            new Conv2D(layerName + "block1-" + "conv_ds",
                       planes, 1, false, stride),
            new Batchnorm2D(layerName + "block1-" + "bn_ds"));
    }

    Layer *newLayer{nullptr};
    if (blockType_ == ResNetBlockType::BASIC_BLOCK) {
        newLayer = this->AddBasicBlock(layerName + "block1-", lastLayer, planes,
                                       stride, downsampleLayer);
        newLayer = this->AddBasicBlock(
                layerName + "block2-", newLayer,
                planes, 1, std::pair<Layer *, Layer *>{nullptr, nullptr});
    } else {
        std::cout << "\n[Error] Only support BasicBlock. \n";
    }
    return newLayer;
}

Layer *ResNet::AddBasicBlock(std::string blockName, Layer *lastLayer,
                             int planes, int stride,
                             std::pair<Layer *, Layer *> downsampleLayer) {

    Layer *conv1 = new Conv2D(blockName + "conv1", planes, 3, false, stride, 1);
    Layer *bn1 = new Batchnorm2D(blockName + "bn1");
    Layer *relu1 = new Activation(blockName + "relu1");
    Layer *conv2 = new Conv2D(blockName + "conv2", planes, 3, false, 1, 1);
    Layer *bn2 = new Batchnorm2D(blockName + "bn2", true);
    Layer *relu2 = new Activation(blockName + "relu2");

    Layer *split{nullptr};
    Layer *res{nullptr};

    if (downsampleLayer.first != nullptr) {
        split = new Split(blockName + "split", conv1, downsampleLayer.first);
        res = new Residual(blockName + "res", bn2, downsampleLayer.second);
        layerGraph_.AddEdge(split, downsampleLayer.first);
        layerGraph_.AddEdge(downsampleLayer.first, downsampleLayer.second);
        layerGraph_.AddEdge(downsampleLayer.second, res);
    } else {
        res = new Residual(blockName + "res");
        split = new Split(blockName + "split", conv1, res);
        ((Residual *)res)->inputLayer1_ = bn2;
        ((Residual *)res)->inputLayer2_ = split;
        layerGraph_.AddEdge(split, res);
    }

    static int count = 0;
    layerGraph_.AddEdge(lastLayer, split);
    layerGraph_.AddEdge(split, conv1);
    layerGraph_.AddEdge(conv1, bn1);
    layerGraph_.AddEdge(bn1, relu1);
    layerGraph_.AddEdge(relu1, conv2);
    layerGraph_.AddEdge(conv2, bn2);
    layerGraph_.AddEdge(bn2, res);
    layerGraph_.AddEdge(res, relu2);

    return relu2;
}


// alocate feature memory
bool ResNet::Initialize(std::vector<d_type> input) {
    input_ = input;
    std::array<int, 4> shape;
    shape[0] = batch_size_;
    shape[1] = 3;
    shape[2] = 224;
    shape[3] = 224;

    // 用于统计整体size
    length_features_ = shape[0] * shape[1] * shape[2] * shape[3];

    // 设置layer0的input shape
    layerGraph_.layers_[0]->in_shape_ = shape;
    for (auto layer : layerGraph_.layers_) {
        // 设置output shape，并更新至next layers的input shape
        layer->InitFeatureShape();
        for (auto nextLayer : layerGraph_.edgeGraph_[layer]) {
            nextLayer->in_shape_ = layer->out_shape_;
        }
        int layer_length_feature = layer->out_shape_[0] * layer->out_shape_[1] *
                                   layer->out_shape_[2] * layer->out_shape_[3];
        // 统计到整体feature size
        length_features_ += layer_length_feature;
    }

    // malloc for features
    rtError_t error = rtMalloc((void **)&d_features_, sizeof(d_type) * length_features_, RT_MEMORY_HBM);
    EXPECT_EQ(error, RT_ERROR_NONE);
    std::cout << "length_features = " << length_features_ << std::endl;

    // 移动指针
    d_ptr d_ptr_feature = d_features_;
    // 分配 for input0
    layerGraph_.layers_[0]->input_ = d_ptr_feature;
    int in_length = layerGraph_.layers_[0]->in_shape_[0] *
                    layerGraph_.layers_[0]->in_shape_[1] *
                    layerGraph_.layers_[0]->in_shape_[2] *
                    layerGraph_.layers_[0]->in_shape_[3];
    // 分配后移动
    d_ptr_feature += in_length;
    for (auto layer : layerGraph_.layers_) {

        int out_length = layer->out_shape_[0] * layer->out_shape_[1] *
                         layer->out_shape_[2] * layer->out_shape_[3];

        // 分配 for each layer's output
        layer->output_ = d_ptr_feature;
        // and 更新到每个next layer的input上
        for (auto nextLayer : layerGraph_.edgeGraph_[layer]) {
            nextLayer->input_ = d_ptr_feature;
        }
        // 移动指针
        d_ptr_feature += out_length;
    }
    bool loadweights = true;
    this->LoadWeights(loadweights);

    error = rtMalloc((void **)&d_alpha, 2 * sizeof(d_type), RT_MEMORY_HBM);
    EXPECT_EQ(error, RT_ERROR_NONE);
    d_beta = d_alpha + 1;
    d_type alpha = (d_type)1.0f, beta = (d_type)0.0f;
    error = rtMemcpy(d_alpha, sizeof(d_type), &alpha, sizeof(d_type), RT_MEMCPY_HOST_TO_DEVICE);
    EXPECT_EQ(error, RT_ERROR_NONE);
    error = rtMemcpy(d_beta, sizeof(d_type), &beta, sizeof(d_type), RT_MEMCPY_HOST_TO_DEVICE);
    EXPECT_EQ(error, RT_ERROR_NONE);
    return true;
}

// allocate weight memory
void ResNet::LoadWeights(bool load) {
    // 收集各层的layer和bias的shape
    int i = 0;
    int length_weights = 0, length_biases = 0;
    std::vector<int> len_weight(layerGraph_.layers_.size(), 0),
        len_bias(layerGraph_.layers_.size(), 0);
    for (auto layer : layerGraph_.layers_) {
        layer->InitWeightsShape();
        // 从shape转成长度，并收集
        len_weight[i] = shape4_size(layer->weights_shape_);
        length_weights += len_weight[i];
        len_bias[i] = shape4_size(layer->biases_shape_);
        length_biases += len_bias[i];
        i++;
    }
    length_weights_ = length_weights;
    length_biases_ = length_biases;
    // malloc for weights and biases
    rtError_t error = rtMalloc((void **)&d_weights_, sizeof(d_type) * length_weights, RT_MEMORY_HBM);
    EXPECT_EQ(error, RT_ERROR_NONE);
    error = rtMalloc((void **)&d_biases_, sizeof(d_type) * length_biases, RT_MEMORY_HBM);
    EXPECT_EQ(error, RT_ERROR_NONE);
    std::cout << "length_params = " << length_weights + length_biases << std::endl;
    // load weights
    if (load) {
      error = rtMemcpy(d_weights_, sizeof(d_type) * length_weights, src_model_.data(),sizeof(d_type) * length_weights, RT_MEMCPY_HOST_TO_DEVICE);
      EXPECT_EQ(error, RT_ERROR_NONE);
      error = rtMemcpy(d_biases_, sizeof(d_type) * length_biases, src_model_.data() + length_weights,sizeof(d_type) * length_biases, RT_MEMCPY_HOST_TO_DEVICE);
      EXPECT_EQ(error, RT_ERROR_NONE);
    }
    // 指针
    d_ptr d_ptr_grad_weights = d_weights_;
    d_ptr d_ptr_grad_biases = d_biases_;
    i = 0;
    // 分配 for 每一层
    for (auto layer : layerGraph_.layers_) {
        if (len_weight[i] != 0) {
            layer->weights_ = d_ptr_grad_weights;
            d_ptr_grad_weights += len_weight[i];
            layer->biases_ = d_ptr_grad_biases;
            d_ptr_grad_biases += len_bias[i];
        }
        i++;
    }
}

// #define PROFILE_RESNET_END2END

void ResNet::Solve() {
    // 准备 input0, copy 到相应的 device mem
    // 依次调用各层的Forward
    int batch_count_train = dataset_length_ / batch_size_;
    int input_size = 224 * 224 * 3;

    // load input_ to device and train
    for (int step = 0; step < batch_count_train; step++) {
      rtError_t error = rtMemcpy(this->layerGraph_.layers_[0]->input_, sizeof(d_type) * input_size, input_.data(),sizeof(d_type) * input_size, RT_MEMCPY_HOST_TO_DEVICE);
      EXPECT_EQ(error, RT_ERROR_NONE);

#ifdef PROFILE_RESNET_END2END
        double t_mean = 0.0;
        int t_warm = 10, t_repeat = 100;
        for (int _i = 0; _i < t_warm ; _i++) {
            for (auto layer : layerGraph_.layers_) {
                layer->Forward();
            }
        }
        rtEvent_t cu_stt, cu_end;
        CUDA_CHECK(rtEventCreate(&cu_stt));
        CUDA_CHECK(rtEventCreate(&cu_end));
        CUDA_CHECK(rtEventRecord(cu_stt));
        for (int _i = 0; _i < t_repeat; _i++) {
            for (auto layer : layerGraph_.layers_) {
                layer->Forward();
            }
        }
        CUDA_CHECK(rtEventRecord(cu_end));
        CUDA_CHECK(rtEventSynchronize(cu_stt));
        CUDA_CHECK(rtEventSynchronize(cu_end));
        float elapsed_ms = 0;
        CUDA_CHECK(rtEventElapsedTime(&elapsed_ms, cu_stt, cu_end));
        t_mean = (double) elapsed_ms / t_repeat;
        std::cout << "resnet end2end: " << t_mean << " ms" << std::endl;
#else
        for (auto layer : layerGraph_.layers_) {
          layer->Forward();
        }
#endif
    }


#ifdef PROFILE_RESNET
    std::cout << "layers_total: " << layer_total_ms << " ms" << std::endl;
#endif
}

bool ResNet::Fetch(std::vector<d_type> &output) {
    auto last_layer = *layerGraph_.layers_.rbegin();
    d_ptr output_ = last_layer->GetOutput();
    rtError_t error = rtMemcpy(output.data(), imagenet_classes_ * sizeof(d_type), output_, imagenet_classes_ * sizeof(d_type), RT_MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(error, RT_ERROR_NONE);
    return true;
}

void ResNet::Finalize() {
    // free and destroy
    rtFree(d_features_);
    rtFree(d_weights_);
    rtFree(d_biases_);
    DestoryResource();
}

// test.cc
std::vector<float> ReadFloatFromBinaryFile(const std::string &path) {
    std::ifstream in_file(path, std::ios::binary);
    if (!in_file.good()) {
        fprintf(stderr, "Can't open file : %s\n", path.c_str());
    }
    in_file.seekg(0, std::ios::end);
    int count = in_file.tellg() / sizeof(float);
    std::vector<float> buf(count);
    in_file.seekg(0, std::ios::beg);
    in_file.read((char *)buf.data(), count * sizeof(float));
    return buf;
}

#include <algorithm>
// 定义结构体用于保存原始序号和值
struct IndexedValue {
    float value;
    size_t index;
};

// 自定义比较函数，用于std::sort
bool compareIndexedValue(const IndexedValue& a, const IndexedValue& b) {
    return a.value > b.value; // 降序排列
}

int main(int argc, const char* argv[]) {
// #ifdef LOAD_FILE
    std::vector<float> input = ReadFloatFromBinaryFile("../../data/resnet_input_params.bin");
    std::vector<float> model = ReadFloatFromBinaryFile("../../data/resnet_model_params.bin");

    printf("input size: %d, model size: %d\n", input.size(), model.size());
// #else
//     std::vector<float> input, model;
//     input.resize(150528); // 224 * 224 * 3 * 1
//     model.resize(11689512);
// #endif
    // std::vector<float> expect_result;
    std::vector<float> expect_result = ReadFloatFromBinaryFile("../../data/expect_result.bin");
    expect_result.resize(1000);

    std::vector<float> model_params(model.size());
    std::vector<float> input_params(input.size());
    std::copy(model.cbegin(), model.cend(), model_params.begin());
    std::copy(input.cbegin(), input.cend(), input_params.begin());
    
    std::vector<float> output(expect_result.size());
    std::vector<float> output_result(output);

    auto network = CreateResNet(model_params);
    network->Initialize(input_params);
    network->Solve();
    network->Fetch(output_result);
    network->Finalize();

    // std::cout << "result[0] = " << output_result[0] << std::endl;
    float det = 0.0;
    for (int i = 0; i < expect_result.size(); i++) {
        det += fabs(expect_result[i] - output_result[i]);
    }
    printf("ave det is %.10f\n", det / expect_result.size());

    return 0;
}

