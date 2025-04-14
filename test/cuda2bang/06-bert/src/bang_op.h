#ifndef BANG_OP_H
#define BANG_OP_H

namespace bert {

enum BertScaleParams {
  kBatchSize = 1,
  kSeqLength = 384,
  kHeadNum = 12,
  kHeadSize = 64,
  kLayerNum = 12,
  kHiddenSize = 4,
  kHiddenDim = kHeadNum * kHeadSize,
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
  float *d_query_weight;  // [kHiddenDim, kHiddenDim]
  float *d_query_bias;    // [kHiddenDim]
  float *d_key_weight;    // [kHiddenDim, kHiddenDim]
  float *d_key_bias;      // [kHiddenDim]
  float *d_value_weight;  // [kHiddenDim, kHiddenDim]
  float *d_value_bias;    // [kHiddenDim]
  float *d_output_weight; // [kHiddenDim, kHiddenDim]
  float *d_output_bias;   // [kHiddenDim]
};

struct LayerNormWeight {
  float *d_gamma; // [kHiddenDim]
  float *d_beta;  // [kHiddenDim]
};

struct FFNWeight {
  float *d_inter_weight;  // [kHiddenDim, kHiddenSize*kHiddenDim]
  float *d_inter_bias;    // [kHiddenSize*kHiddenDim]
  float *d_output_weight; // BertWeight*kHiddenSize
  float *d_output_bias;   // BertWordVec
};

struct AttentionParam {
  float *d_from_tensor; // [kSeqLength, kHiddenDim]
  float *d_attr_mask;   // [kSeqLength, kSeqLength]
  float *d_attr_out;    // [kSeqLength, kHiddenDim]
  AttentionWeight d_self_attention;
};

struct BertParam {
  float *d_from_tensor; // [kSeqLength, kHiddenDim]
  float *d_attr_mask;   // BertAttrMask
  float *d_transformer_out;
  AttentionWeight d_self_attention;
  LayerNormWeight d_self_layernorm;
  FFNWeight d_ffn;
  LayerNormWeight d_ffn_layernorm;
};

class Attention {
public:
  void Initialize(AttentionParam param);
  void Solve();
  void Finalize();

private:
  AttentionParam param_;

  float *d_query_buf_;     // [kSeqLength, kHiddenDim]
  float *d_key_buf_;       // [kSeqLength, kHiddenDim]
  float *d_value_buf_;     // [kSeqLength, kHiddenDim]
  float *d_q_bias_buf_;    // [kSeqLength, kHiddenDim]
  float *d_k_bias_buf_;    // [kSeqLength, kHiddenDim]
  float *d_v_bias_buf_;    // [kSeqLength, kHiddenDim]
  float *d_q_reshape_buf_; // [kHeadNum, kSeqLength, kHeadSize]
  float *d_k_reshape_buf_; // [kHeadNum, kSeqLength, kHeadSize]
  float *d_v_reshape_buf_; // [kHeadNum, kSeqLength, kHeadSize]
  float *d_qk_buf_;        // [kHeadNum, kSeqLength, kSeqLength]
  float *d_transpose_dst_; // [kHeadNum, kSeqLength, kHeadSize]
};

class Bert {
public:
  explicit Bert(float *src_model);
  bool Initialize(float *input);
  void Solve();
  bool Fetch(float *output);
  void Finalize();

private:
  BertParam param_;
  Attention attention_;

  float *d_attr_out_buf_;             // [kSeqLength, kHiddenDim]
  float *d_attr_matmul_buf_;          // [kSeqLength, kHiddenDim]
  float *d_inter_matmul_buf_;         // [kSeqLength, kHiddenSize*kHiddenDim]
  float *d_attr_matmul_unnormed_buf_; // BertInput
};

extern void layernorm(float *inout, float *gamma,
                      float *beta);
extern void activate(float *inout);
extern void add_bias(float *input, float *bias,
                     float *output);
extern void add_bias_large(float *input, float *bias,
                           float *output);
extern void add_input(float *output, float *input);
extern void softmax(float *qk_buffer, float *attr_mask, float scalar);
extern void reshape_384768_1238464(float *input, float *output);
extern void transpose(float *input, float *output);

#endif // BANG_OP_H