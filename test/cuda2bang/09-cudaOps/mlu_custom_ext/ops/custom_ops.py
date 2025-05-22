
import torch
from torch import Tensor


def batch_norm_mlu(input:Tensor,gamma:Tensor,beta:Tensor,running_mean:Tensor,running_var:Tensor):
    return torch.ops.mlu_custom_ext.batch_norm_mlu(input,gamma,beta,running_mean,running_var,)

def diag_matmul_mlu(diag:Tensor,mat:Tensor,):
    return torch.ops.mlu_custom_ext.diag_matmul_mlu(diag,mat,)

def maxpool3d_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.maxpool3d_mlu(input,)

def symmetric_matmul_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.symmetric_matmul_mlu(A,B,)

def conv_transposed_2d_asymm_inp_asymm_mlu(input:Tensor,weight:Tensor,):
    return torch.ops.mlu_custom_ext.conv_transposed_2d_asymm_inp_asymm_mlu(input,weight,)

def scan_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.scan_mlu(input,)

def matmul_7_mlu(A:Tensor,B_T:Tensor,):
    return torch.ops.mlu_custom_ext.matmul_7_mlu(A,B_T,)

def max_reduction_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.max_reduction_mlu(x,)

def matmul_4_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.matmul_4_mlu(A,B,)

def rms_norm_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.rms_norm_mlu(x,)

def batched_matmul_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.batched_matmul_mlu(A,B,)

def mse_mlu(predictions:Tensor,targets:Tensor,):
    return torch.ops.mlu_custom_ext.mse_mlu(predictions,targets,)

def conv_transposed_2d_asymm_inp_asymm_padded_mlu(input:Tensor,weight:Tensor,):
    return torch.ops.mlu_custom_ext.conv_transposed_2d_asymm_inp_asymm_padded_mlu(input,weight,)

def frobenius_norm_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.frobenius_norm_mlu(input,)

def leaky_relu_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.leaky_relu_mlu(input,)

def cumprod_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.cumprod_mlu(x,)

def conv_std_3d_sq_inp_sq_mlu(input:Tensor,weight:Tensor):
    return torch.ops.mlu_custom_ext.conv_std_3d_sq_inp_sq_mlu(input,weight)

def l1_norm_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.l1_norm_mlu(x,)

def matmul_6_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.matmul_6_mlu(A,B,)

def maxpool1d_mlu_forward(input:Tensor,):
    return torch.ops.mlu_custom_ext.maxpool1d_mlu_forward(input,)

def smooth_l1_loss_mlu(predictions:Tensor,targets:Tensor,):
    return torch.ops.mlu_custom_ext.smooth_l1_loss_mlu(predictions,targets,)

def min_reduction_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.min_reduction_mlu(input,)

def sum_reduction_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.sum_reduction_mlu(x,)

def swish_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.swish_mlu(input,)

def selu_forward_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.selu_forward_mlu(x,)

def matmul_5_mlu(a:Tensor,b:Tensor,):
    return torch.ops.mlu_custom_ext.matmul_5_mlu(a,b,)

def gelu_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.gelu_mlu(input,)

def cosine_similarity_loss_mlu(predictions:Tensor,targets:Tensor,):
    return torch.ops.mlu_custom_ext.cosine_similarity_loss_mlu(predictions,targets,)

def hardtanh_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.hardtanh_mlu(input,)

def matrix_multiply_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.matrix_multiply_mlu(A,B,)

def reverse_cumsum_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.reverse_cumsum_mlu(x,)

def cross_entropy_mlu(predictions:Tensor,targets:Tensor,):
    return torch.ops.mlu_custom_ext.cross_entropy_mlu(predictions,targets,)

def elu_forward_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.elu_forward_mlu(input,)

def argmax_dim1_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.argmax_dim1_mlu(input,)

def mean_reduction_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.mean_reduction_mlu(input,)

def max_pool2d_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.max_pool2d_mlu(x,)

def triplet_margin_loss_mlu(anchor:Tensor,positive:Tensor,negative:Tensor,):
    return torch.ops.mlu_custom_ext.triplet_margin_loss_mlu(anchor,positive,negative,)

def lower_triangular_matmul_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.lower_triangular_matmul_mlu(A,B,)

def kl_div_mlu(log_predictions:Tensor,targets:Tensor,):
    return torch.ops.mlu_custom_ext.kl_div_mlu(log_predictions,targets,)

def matmul_2_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.matmul_2_mlu(A,B,)

def matmul_8_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.matmul_8_mlu(A,B,)

def matrix_scalar_mul_mlu(A:Tensor,):
    return torch.ops.mlu_custom_ext.matrix_scalar_mul_mlu(A,)

def l2_normalize_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.l2_normalize_mlu(x,)

def tensor_matrix_multiply_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.tensor_matrix_multiply_mlu(A,B,)

def tanh_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.tanh_mlu(input,)

def softmax_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.softmax_mlu(input,)

def triu_matmul_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.triu_matmul_mlu(A,B,)

def log_softmax_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.log_softmax_mlu(input,)

def relu_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.relu_mlu(input,)

def softplus_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.softplus_mlu(input,)

def product_reduction_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.product_reduction_mlu(input,)

def softsign_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.softsign_mlu(x,)

def instance_norm_forward(x:Tensor,gamma:Tensor,beta:Tensor,):
    return torch.ops.mlu_custom_ext.instance_norm_forward(x,gamma,beta,)

def layer_norm_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.layer_norm_mlu(input,weight,bias,)

def argmin_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.argmin_mlu(input,)

def matvec_mul_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.matvec_mul_mlu(A,B,)

def masked_cumsum_mlu(x:Tensor,mask:Tensor,):
    return torch.ops.mlu_custom_ext.masked_cumsum_mlu(x,mask,)

def avg_pool2d_mlu_forward(input:Tensor,):
    return torch.ops.mlu_custom_ext.avg_pool2d_mlu_forward(input,)

def new_gelu_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.new_gelu_mlu(x,)

def sigmoid_mlu_forward(input:Tensor,):
    return torch.ops.mlu_custom_ext.sigmoid_mlu_forward(input,)

def hardsigmoid_mlu(input:Tensor,):
    return torch.ops.mlu_custom_ext.hardsigmoid_mlu(input,)

def tensor_matmul_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.tensor_matmul_mlu(A,B,)

def matmul_3_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.matmul_3_mlu(A,B,)

def conv_std_3d_asymm_inp_asymm_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_std_3d_asymm_inp_asymm_mlu(input,weight,bias,)

def tall_skinny_matmul_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.tall_skinny_matmul_mlu(A,B,)

def matmul_lower_triu_mlu(A:Tensor,B:Tensor,):
    return torch.ops.mlu_custom_ext.matmul_lower_triu_mlu(A,B,)

def instance_norm_mlu(x:Tensor,gamma:Tensor,beta:Tensor):
    return torch.ops.mlu_custom_ext.instance_norm_mlu(x,gamma,beta,)

def avg_pool1d_mlu(x:Tensor):
    return torch.ops.mlu_custom_ext.avg_pool1d_mlu(x,)

def avg_pool3d_mlu(input:Tensor):
    return torch.ops.mlu_custom_ext.avg_pool3d_mlu(input,)

def group_norm_mlu(input:Tensor,gamma:Tensor,beta:Tensor,):
    return torch.ops.mlu_custom_ext.group_norm_mlu(input,gamma,beta,)

def conv_std_2d_asymm_inp_sq_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_std_2d_asymm_inp_sq_mlu(input,weight,bias,)

def conv_std_2d_asymm_inp_asymm_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_std_2d_asymm_inp_asymm_mlu(input,weight,bias,)

def conv_std_2d_sq_inp_asymm_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_std_2d_sq_inp_asymm_mlu(input,weight,bias,)

def conv_transposed_2d_sq_inp_sq_mlu(input:Tensor,weight:Tensor,):
    return torch.ops.mlu_custom_ext.conv_transposed_2d_sq_inp_sq_mlu(input,weight,)

def conv_transposed_2d_asymm_inp_sq_mlu(input:Tensor,weight:Tensor,):
    return torch.ops.mlu_custom_ext.conv_transposed_2d_asymm_inp_sq_mlu(input,weight,)

def conv_std_2d_sq_inp_sq_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_std_2d_sq_inp_sq_mlu(input,weight,bias,)

def conv_transposed_2d_sq_inp_asymm_mlu(input:Tensor,weight:Tensor,):
    return torch.ops.mlu_custom_ext.conv_transposed_2d_sq_inp_asymm_mlu(input,weight,)

def conv_pointwise_2d_mlu(x:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_pointwise_2d_mlu(x,weight,bias,)

def conv_trans_3d_asymm_inp_asymm_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_trans_3d_asymm_inp_asymm_mlu(input,weight,bias,)

def conv_trans_3d_asymm_inp_sq_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_trans_3d_asymm_inp_sq_mlu(input,weight,bias,)

def conv_trans_3d_asymm_inp_asymm_spg_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_trans_3d_asymm_inp_asymm_spg_mlu(input,weight,bias,)

def conv_trans_3d_asymm_inp_sq_spg_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_trans_3d_asymm_inp_sq_spg_mlu(input,weight,bias,)

def conv_depthwise_2d_sq_inp_sq_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_depthwise_2d_sq_inp_sq_mlu(input,weight,bias,)

def conv_depthwise_2d_sq_inp_asymm_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_depthwise_2d_sq_inp_asymm_mlu(input,weight,bias,)

def conv_depthwise_2d_asymm_inp_sq_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_depthwise_2d_asymm_inp_sq_mlu(input,weight,bias,)

def conv_depthwise_2d_asymm_inp_asymm_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_depthwise_2d_asymm_inp_asymm_mlu(input,weight,bias,)

def conv_depthwise_separable_2d_mlu(input:Tensor,depthwise_weight:Tensor,pointwise_weight:Tensor,depthwise_bias:Tensor,pointwise_bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_depthwise_separable_2d_mlu(input,depthwise_weight,pointwise_weight,depthwise_bias,pointwise_bias,)

def conv_std_1d_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_std_1d_mlu(input,weight,bias,)

def conv_trans_1d_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_trans_1d_mlu(input,weight,bias,)

def conv_std_3d_asymm_inp_sq_mlu(input:Tensor,weight:Tensor):
    return torch.ops.mlu_custom_ext.conv_std_3d_asymm_inp_sq_mlu(input,weight,)

def conv_std_3d_sq_inp_asymm_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_std_3d_sq_inp_asymm_mlu(input,weight,bias,)

def conv_trans_3d_sq_inp_sq_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_trans_3d_sq_inp_sq_mlu(input,weight,bias,)

def conv_trans_3d_sq_inp_asymm_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_trans_3d_sq_inp_asymm_mlu(input,weight,bias,)

def conv_trans_1d_d_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_trans_1d_d_mlu(input,weight,bias,)

def conv_std_1d_ds_mlu(input:Tensor,weight:Tensor,bias:Tensor,):
    return torch.ops.mlu_custom_ext.conv_std_1d_ds_mlu(input,weight,bias,)

def conv_trans_2d_asymm_inp_asymm_sgpd_mlu(input:Tensor,weight:Tensor,):
    return torch.ops.mlu_custom_ext.conv_trans_2d_asymm_inp_asymm_sgpd_mlu(input,weight,)

def cumsum_exclusive_mlu(x:Tensor,):
    return torch.ops.mlu_custom_ext.cumsum_exclusive_mlu(x,)

def hinge_loss_mlu(predictions:Tensor,targets:Tensor):
    return torch.ops.mlu_custom_ext.hinge_loss_mlu(predictions,targets,)

def conv_trans_2d_asymm_inp_sq_dps_mlu(input:Tensor,weight:Tensor,bias:Tensor):
    return torch.ops.mlu_custom_ext.conv_trans_2d_asymm_inp_sq_dps_mlu(input,weight,bias)

def conv_trans_3d_sq_inp_sq_pds_mlu(input:Tensor,weight:Tensor,bias:Tensor):
    return torch.ops.mlu_custom_ext.conv_trans_3d_sq_inp_sq_pds_mlu(input,weight,bias)

def conv_trans_1d_asymm_inp_sq_psd_mlu(input:Tensor,weight:Tensor,bias:Tensor):
    return torch.ops.mlu_custom_ext.conv_trans_1d_asymm_inp_sq_psd_mlu(input,weight,bias)

def conv_std_2d_sq_inp_asymm_dp_mlu(input:Tensor,weight:Tensor,bias:Tensor):
    return torch.ops.mlu_custom_ext.conv_std_2d_sq_inp_asymm_dp_mlu(input,weight,bias)