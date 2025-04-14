#ifndef CUDA_OP_H
#define CUDA_OP_H

namespace bert {

enum BertScaleParams {
  kBatchSize = 1,
  kSeqLength = 384,
  kHeadNum = 12,
  kHeadSize = 64,
  kLayerNum = 12,
  kHiddenSize = 4,
  kHiddenDim = kHeadNum*  kHeadSize,
};

enum BertGemmParams {
  kWmmaM = 16,
  kWmmaN = 16,
  kWmmaK = 16,
  kChunkK = 4,
  kStage = 3,
  kBlockRowWarps = 2,
  kBlockColWarps = 2,
  kWarpSize = 32,
  kBlockThreads = kBlockRowWarps * kBlockColWarps * kWarpSize,
  kInputSkew = 8,
  kAccSkew = 8,

  kGemmK1WarpRowTiles = 1,
  kGemmK1WarpColTiles = 3,

  kGemmK2WarpRowTiles = 4,
  kGemmK2WarpColTiles = 4,
  kGemmK2BatchedNum = kHeadNum,

  kGemmK3WarpRowTiles = 2,
  kGemmK3WarpColTiles = 2,
  kGemmK3BatchedNum = kHeadNum,

  kGemmK5WarpRowTiles = 4,
  kGemmK5WarpColTiles = 4,

  kGemmK6BlockRowTiles = 4,
  kGemmK6BlockColTiles = 3,
  kGemmK6BlockSliceKTiles = 4,
};

struct BertWordVec {
  float data[kHiddenDim];
};

struct BertWeight {
  float data[kHiddenDim][kHiddenDim];
};

struct BertAttrMask {
  float data[kBatchSize][kSeqLength][kSeqLength];
};

#pragma pack(push, 1)
struct BertInput {
  BertWordVec words[kBatchSize][kSeqLength];
};
#pragma pack(pop)

} // namespace bert

using namespace bert;

struct AttentionWeight {
  float* d_query_weight;
  float* d_query_bias;
  float* d_key_weight;
  float* d_key_bias;
  float* d_value_weight;
  float* d_value_bias;
  float* d_output_weight;
  float* d_output_bias;
};

struct LayerNormWeight {
  float* d_gamma;
  float* d_beta;
};

struct FFNWeight {
  float* d_inter_weight;
  float* d_inter_bias;
  float* d_output_weight;
  float* d_output_bias;
};

struct AttentionParam {
  float* d_from_tensor;
  float* d_attr_mask;
  float* d_attr_out;
  AttentionWeight d_self_attention;
};

struct BertParam {
  float* d_from_tensor;
  float* d_attr_mask;
  float* d_transformer_out;
  AttentionWeight d_self_attention;
  LayerNormWeight d_self_layernorm;
  FFNWeight d_ffn;
  LayerNormWeight d_ffn_layernorm;
};

class Attention {
public:
  void Initialize(AttentionParam param, int max_shm_per_block);
  void Solve();
  void Finalize();

private:
  AttentionParam param_;

  void (*cu_add_bias_)(BertInput* , const BertWordVec* , BertInput* );
  void (*cu_softmax_)(float* , const float* , const float);
  float* d_query_buf_;
  float* d_key_buf_;
  float* d_value_buf_;
  float* d_q_bias_buf_;
  float* d_k_bias_buf_;
  float* d_v_bias_buf_;
  float* d_q_reshape_buf_;
  float* d_k_reshape_buf_;
  float* d_v_reshape_buf_;
  float* d_qk_buf_;
  float* d_transpose_dst_;
};

class Bert {
public:
  explicit Bert(float* src_model);
  bool Initialize(float* input);
  void Solve();
  bool Fetch(float* output);
  void Finalize();

private:
  BertParam param_;
  Attention attention_;
  int max_shm_per_block_;

  void (*cu_add_input_)(BertInput* , const BertInput* );
  void (*cu_add_bias_)(BertInput* , const BertWordVec* , BertInput* );
  void (*cu_add_bias_large_)(BertInput* , const BertWordVec* , BertInput* );
  void (*cu_layernorm_)(BertInput* , const BertWordVec* , const BertWordVec* );
  void (*cu_act_)(BertInput* );
  float* d_attr_out_buf_;
  float* d_attr_matmul_buf_;
  float* d_inter_matmul_buf_;
  float* d_attr_matmul_unnormed_buf_;
};


__global__ void layernorm(BertInput* out, const BertWordVec* gamma,
                          const BertWordVec* beta);
__global__ void activate(BertInput* out);
__global__ void k1_add_bias(BertInput* input, const BertWordVec* bias,
                            BertInput* output);
__global__ void add_bias(BertInput* input, const BertWordVec* bias,
                         BertInput* output);
__global__ void add_bias_large(BertInput* input, const BertWordVec* bias,
                               BertInput* output);
__global__ void add_input(BertInput* output, const BertInput* input);
__global__ void softmax(float* qk_buf_, const float* attr_mask,
                        const float scalar);
__global__ void reshape_384768_1238464(BertInput* input, BertInput* output);
__global__ void transpose(BertInput* src, BertInput* dst);

void cublasMatV2(int M, int N, int K,const float* matrix_a,const float* matrix_b, float* matrix_c);

#endif // CUDA_OP_H