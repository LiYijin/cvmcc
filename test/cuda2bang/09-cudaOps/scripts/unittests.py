
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import torch_mlu
import mlu_custom_ext
import unittest
import os

class TestMLU(unittest.TestCase):

    def test_1_matrix_multiply_mlu(self):
        N = 2048
        A_cpu = torch.randn(N, N)
        B_cpu = torch.randn(N, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.matrix_multiply_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_2_matmul_2_mlu(self):
        M = 1024
        K = 4096
        N = 2048
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(K, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.matmul_2_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_3_batched_matmul_mlu(self):
        batch_size = 128
        m = 128
        k = 256
        n = 512
        A_cpu = torch.randn(batch_size, m, k)
        B_cpu = torch.randn(batch_size, k, n)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.bmm(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.batched_matmul_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_4_matvec_mul_mlu(self):
        M = 256
        K = 2048
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(K, 1)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.matvec_mul_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_5_matrix_scalar_mul_mlu(self):
        M = 128
        N = 4096
        A_cpu = torch.randn(M, N)
        s_cpu = 3.14
        A_mlu = A_cpu.to("mlu")
        result_cpu = A_cpu * s_cpu
        result_mlu = mlu_custom_ext.ops.matrix_scalar_mul_mlu(A_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_6_matmul_3_mlu(self):
        M = 256
        N = 256
        # K = 131072
        K = 4096
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(K, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.matmul_3_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_7_matmul_4_mlu(self):
        M = 4096
        N = 4096
        K = 32
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(K, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.matmul_4_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_8_matmul_5_mlu(self):

        M = 256
        N = 256
        # K = 131072
        K = 4096
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(K, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.matmul_5_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_9_tall_skinny_matmul_mlu(self):
        M = 2048
        N = 16
        A_cpu = torch.randn(M, N)
        B_cpu = torch.randn(N, M)
        result_cpu = torch.matmul(A_cpu, B_cpu)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_mlu = mlu_custom_ext.ops.tall_skinny_matmul_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_10_tensor_matmul_3d_mlu(self):
        N = 16
        M = 128
        K = 128
        L = 1024
        A_cpu = torch.randn(N, M, K)
        B_cpu = torch.randn(K, L)
        result_cpu = torch.matmul(A_cpu, B_cpu)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_mlu = mlu_custom_ext.ops.tensor_matmul_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_11_tensor_matrix_multiply_mlu(self):
        b = 16
        i = 32
        j = 64
        l = 32
        k = 64
        A_cpu = torch.randn(b, i, j, l)
        B_cpu = torch.randn(l, k)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.einsum("bijl,lk->bijk", A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.tensor_matrix_multiply_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_12_matmul_diag_mat_mlu(self):
        N = 64
        A_cpu = torch.randn(N)
        B_cpu = torch.randn(N, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.diag(A_cpu) @ B_cpu
        result_mlu = mlu_custom_ext.ops.diag_matmul_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_13_symmetric_matmul_mlu(self):
        N = 256
        A_cpu = torch.randn(N, N)
        A_cpu = (A_cpu + A_cpu.T) / 2  # Ensure symmetry
        B_cpu = torch.randn(N, N)
        B_cpu = (B_cpu + B_cpu.T) / 2  # Ensure symmetry
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.symmetric_matmul_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_14_matmul_upper_tri_mlu(self):
        N = 64
        A_cpu = torch.triu(torch.randn(N, N))
        B_cpu = torch.triu(torch.randn(N, N))
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.triu(torch.matmul(A_cpu, B_cpu))
        result_mlu = mlu_custom_ext.ops.triu_matmul_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_15_lower_tri_mlu(self):
        N = 64
        A_cpu = torch.tril(torch.randn(N, N))
        B_cpu = torch.tril(torch.randn(N, N))
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.tril(torch.matmul(A_cpu, B_cpu))
        result_mlu = mlu_custom_ext.ops.matmul_lower_triu_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_16_matmul_6_mlu(self):
        M = 128
        K = 512
        N = 256
        A_cpu = torch.randn(K, M)
        B_cpu = torch.randn(K, N)
        A_mlu = A_cpu.T.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu.T, B_cpu)
        result_mlu = mlu_custom_ext.ops.matmul_6_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_17_matmul_7_mlu(self):
        M = 128
        K = 512
        N = 256
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(N, K)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.T.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu.T)
        result_mlu = mlu_custom_ext.ops.matmul_7_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_18_matmul_8_mlu(self):
        M = 128
        K = 512
        N = 256
        A_cpu = torch.randn(K, M)
        B_cpu = torch.randn(N, K)
        A_mlu = A_cpu.T.to("mlu")
        B_mlu = B_cpu.T.to("mlu")
        result_cpu = torch.matmul(A_cpu.T, B_cpu.T)
        result_mlu = mlu_custom_ext.ops.matmul_8_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_19_relu_mlu(self):
        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.relu(x_cpu)
        result_mlu = mlu_custom_ext.ops.relu_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_20_leaky_relu_mlu(self):
        batch_size = 16
        dim = 4096
        negative_slope = 0.01
        A_cpu = torch.randn(batch_size, dim)
        A_mlu = A_cpu.to("mlu")
        result_cpu = F.leaky_relu(A_cpu, negative_slope)
        result_mlu = mlu_custom_ext.ops.leaky_relu_mlu(A_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_21_sigmoid_mlu(self):
        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.sigmoid(x_cpu)
        result_mlu = mlu_custom_ext.ops.sigmoid_mlu_forward(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_22_tanh_mlu(self):

        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.tanh(x_cpu)
        result_mlu = mlu_custom_ext.ops.tanh_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_23_softmax_mlu(self):

        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.softmax(x_cpu, dim=1)
        result_mlu = mlu_custom_ext.ops.softmax_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_24_log_softmax_mlu(self):
        batch_size = 16
        dim = 4096
        sm_dim = 1
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.log_softmax(x_cpu, dim=sm_dim)
        result_mlu = mlu_custom_ext.ops.log_softmax_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_25_swish_mlu(self):
        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = x_cpu * torch.sigmoid(x_cpu)
        result_mlu = mlu_custom_ext.ops.swish_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_26_gelu_mlu(self):

        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.gelu(x_cpu, approximate="tanh")
        result_mlu = mlu_custom_ext.ops.gelu_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_27_selu_forward_mlu(self):

        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.selu(x_cpu)
        result_mlu = mlu_custom_ext.ops.selu_forward_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_28_hardsigmoid_mlu(self):

        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.hardsigmoid(x_cpu)
        result_mlu = mlu_custom_ext.ops.hardsigmoid_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_29_softplus_mlu(self):

        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.softplus(x_cpu)
        result_mlu = mlu_custom_ext.ops.softplus_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_30_softsign_mlu(self):
        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.softsign(x_cpu)
        result_mlu = mlu_custom_ext.ops.softsign_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_31_elu_forward_mlu(self):

        batch_size = 16
        dim = 4096
        alpha = 1.0
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.elu(x_cpu, alpha=alpha)
        result_mlu = mlu_custom_ext.ops.elu_forward_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_32_hard_tanh_mlu(self):
        batch_size = 16
        dim = 4096
        min_val = -1.0
        max_val = 1.0
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.hardtanh(x_cpu, min_val=min_val, max_val=max_val)
        result_mlu = mlu_custom_ext.ops.hardtanh_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_33_batch_norm_mlu(self):
        batch_size = 16
        num_features = 64
        dim1 = 64
        dim2 = 64
        momentum = 0.1
        eps = 1e-5
        x_cpu = torch.randn(batch_size, num_features, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        weight_cpu = torch.ones(num_features)
        bias_cpu = torch.zeros(num_features)
        running_mean_cpu = torch.zeros(num_features)
        running_var_cpu = torch.ones(num_features)

        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")
        running_mean_mlu = running_mean_cpu.to("mlu")
        running_var_mlu = running_var_cpu.to("mlu")
        result_cpu = F.batch_norm(
        x_cpu,
        running_mean_cpu,
        running_var_cpu,
        weight_cpu,
        bias_cpu,
        training=False,
        momentum=momentum,
        eps=eps,
        )
        result_mlu = mlu_custom_ext.ops.batch_norm_mlu(
        x_mlu,
        weight_mlu,
        bias_mlu,
        running_mean_mlu,
        running_var_mlu
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_34_instance_norm_mlu(self):
        batch_size = 16
        num_features = 64
        dim1 = 16
        dim2 = 16
        x_cpu = torch.randn(batch_size, num_features, dim1, dim2)
        gamma_cpu = torch.ones(num_features)
        beta_cpu = torch.zeros(num_features)
        epsilon = 1e-5
        x_mlu = x_cpu.to("mlu")
        gamma_mlu = gamma_cpu.to("mlu")
        beta_mlu = beta_cpu.to("mlu")
        result_cpu = F.instance_norm(x_cpu, weight=gamma_cpu, bias=beta_cpu, eps=epsilon)
        result_mlu = mlu_custom_ext.ops.instance_norm_mlu(x_mlu, gamma_mlu, beta_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_35_group_norm_mlu(self):
        batch_size = 16
        num_features = 64
        dim1 = 16
        dim2 = 16
        x_cpu = torch.randn(batch_size, num_features, dim1, dim2)
        gamma_cpu = torch.ones(num_features)
        beta_cpu = torch.zeros(num_features)
        epsilon = 1e-5
        x_mlu = x_cpu.to("mlu")
        gamma_mlu = gamma_cpu.to("mlu")
        beta_mlu = beta_cpu.to("mlu")
        result_cpu = F.group_norm(x_cpu, num_groups=64, weight=gamma_cpu, bias=beta_cpu, eps=epsilon)
        result_mlu = mlu_custom_ext.ops.group_norm_mlu(x_mlu, gamma_mlu, beta_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_36_rms_norm_mlu(self):
        batch_size = 16
        features = 64
        dim1 = 64
        dim2 = 64
        eps = 1e-5
        x_cpu = torch.randn(batch_size, features, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        rms = torch.sqrt(torch.mean(x_cpu**2, dim=1, keepdim=True) + eps)
        result_cpu = x_cpu / rms
        result_mlu = mlu_custom_ext.ops.rms_norm_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_37_forbenius_mlu(self):
        batch_size = 16
        features = 64
        dim1 = 64
        dim2 = 64
        x_cpu = torch.randn(batch_size, features, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        norm = torch.norm(x_cpu, p="fro")
        result_cpu = x_cpu / norm
        result_mlu = mlu_custom_ext.ops.frobenius_norm_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_38_l1_norm_mlu(self):
        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = x_cpu / torch.sum(torch.abs(x_cpu), dim=1, keepdim=True)
        result_mlu = mlu_custom_ext.ops.l1_norm_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_39_l2_normalize_mlu(self):
        batch_size = 16
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.normalize(x_cpu, p=2, dim=1)
        result_mlu = mlu_custom_ext.ops.l2_normalize_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)
    
    def test_40_layer_norm_mlu(self):
        batch_size = 16
        num_features = 64
        dim1 = 16
        dim2 = 16
        x_cpu = torch.randn(batch_size, num_features, dim1, dim2)
        gamma_cpu = torch.ones(num_features)
        beta_cpu = torch.zeros(num_features)
        epsilon = 1e-5
        x_mlu = x_cpu.to("mlu")
        gamma_mlu = gamma_cpu.to("mlu")
        beta_mlu = beta_cpu.to("mlu")
        result_cpu = F.group_norm(x_cpu, num_groups=64, weight=gamma_cpu, bias=beta_cpu, eps=epsilon)
        result_mlu = mlu_custom_ext.ops.layer_norm_mlu(x_mlu, gamma_mlu, beta_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_41_maxpool1d_mlu_forward(self):
        batch_size = 16
        features = 64
        sequence_length = 64
        kernel_size = 4
        stride = 2
        padding = 1
        dilation = 1
        return_indices = False
        x_cpu = torch.randn(batch_size, features, sequence_length)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.max_pool1d(
        x_cpu,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        return_indices=return_indices,
        )
        result_mlu = mlu_custom_ext.ops.maxpool1d_mlu_forward(
        x_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)
    
    def test_42_max_pooling_2d_mlu(self):
        batch_size = 16
        channels = 32
        height = 128
        width = 128
        kernel_size = 2
        stride = 2
        padding = 0
        dilation = 3
        x_cpu = torch.randn(batch_size, channels, height, width)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.max_pool2d(
        x_cpu, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation
        )
        result_mlu = mlu_custom_ext.ops.max_pool2d_mlu(
        x_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)
    
    def test_43_max_pooling_3d_mlu(self):
        batch_size = 16
        channels = 32
        dim1 = 64
        dim2 = 64
        dim3 = 64
        kernel_size = 3
        stride = 2
        padding = 0
        dilation = 3
        return_indices = False
        ceil_mode = False
        x_cpu = torch.randn(batch_size, channels, dim1, dim2, dim3)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.max_pool3d(
        x_cpu,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dilation,
        return_indices=return_indices,
        ceil_mode=ceil_mode,
        )
        result_mlu = mlu_custom_ext.ops.maxpool3d_mlu(
        x_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_44_avg_pooling_1d_mlu(self):
        batch_size = 16
        features = 64
        sequence_length = 64
        kernel_size = 4
        stride = 2
        padding = 1

        x_cpu = torch.randn(batch_size, features, sequence_length)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.avg_pool1d(
        x_cpu,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        )
        result_mlu = mlu_custom_ext.ops.avg_pool1d_mlu(
        x_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_45_avg_pooling_2d_mlu(self):
        batch_size = 16
        channels = 64
        height = 256
        width = 256
        kernel_size = 3
        stride = None  # Defaults to kernel_size
        padding = 0
        x_cpu = torch.randn(batch_size, channels, height, width)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.avg_pool2d(x_cpu, kernel_size=kernel_size, stride=stride, padding=padding)
        result_mlu = mlu_custom_ext.ops.avg_pool2d_mlu_forward(
        x_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_46_avg_pooling_3d_mlu(self):
        batch_size = 16
        channels = 32
        dim1 = 64
        dim2 = 64
        dim3 = 64
        kernel_size = 3
        stride = 2
        padding = 0

        x_cpu = torch.randn(batch_size, channels, dim1, dim2, dim3)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.avg_pool3d(
        x_cpu,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        )
        result_mlu = mlu_custom_ext.ops.avg_pool3d_mlu(
        x_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_47_sum_reduction_mlu(self):

        batch_size = 16
        dim1 = 64
        dim2 = 64
        reduce_dim = 1
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.sum(x_cpu, dim=reduce_dim, keepdim=True)
        result_mlu = mlu_custom_ext.ops.sum_reduction_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_48_mean_reduction_mlu(self):
        batch_size = 16
        dim1 = 64
        dim2 = 64
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.mean(x_cpu, dim=1)
        result_mlu = mlu_custom_ext.ops.mean_reduction_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_49_max_reduction_mlu(self):
        batch_size = 16
        dim1 = 64
        dim2 = 64
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.max(x_cpu, dim=1)[0]
        result_mlu = mlu_custom_ext.ops.max_reduction_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_50_product_reduction_mlu(self):
        batch_size = 16
        dim1 = 64
        dim2 = 64
        reduction_dim = 1
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.prod(x_cpu, dim=reduction_dim)
        result_mlu = mlu_custom_ext.ops.product_reduction_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_51_argmax_mlu(self):
        batch_size = 16
        dim1 = 64
        dim2 = 64
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.argmax(x_cpu, 1)
        result_mlu = mlu_custom_ext.ops.argmax_dim1_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_52_argmin_mlu(self):
        batch_size = 16
        dim1 = 64
        dim2 = 64
        dim = 1
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.argmin(x_cpu, dim)
        result_mlu = mlu_custom_ext.ops.argmin_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_53_min_reduction_mlu(self):
        batch_size = 16
        dim1 = 64
        dim2 = 64
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.min(x_cpu, dim=1)[0]
        result_mlu = mlu_custom_ext.ops.min_reduction_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_54_conv_standard_3d_sq_inp_sq_mlu(self):
        batch_size = 1
        in_channels = 1
        out_channels = 1
        input_depth = 5
        input_height = 5
        input_width = 5

        kernel_depth = 3
        kernel_height = 3
        kernel_width = 3

        stride_d, stride_h, stride_w = 1, 1, 1
        padding_d, padding_h, padding_w = 1, 1, 1

        input_cpu = torch.randn(batch_size, in_channels, input_depth, input_height, input_width)
        weight_cpu = torch.randn(out_channels, in_channels, kernel_depth, kernel_height, kernel_width)
        input_mlu = input_cpu.to("mlu")
        weight_mlu = weight_cpu.to("mlu")

        result_cpu = F.conv3d(
            input_cpu,
            weight_cpu,
            stride=(stride_d, stride_h, stride_w),
            padding=(padding_d, padding_h, padding_w)
        )
        result_mlu = mlu_custom_ext.ops.conv_std_3d_sq_inp_sq_mlu(input_mlu, weight_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_55_conv_std_2d_asymm_inp_sq_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_size = 3
        width = 64
        height = 32  # Asymmetric input
        stride = 1
        padding = 0
        dilation = 1
        groups = 1
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv2d(
            input_cpu,
            weight_cpu,
            bias_cpu,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_std_2d_asymm_inp_sq_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_56_conv_std_2d_asymm_inp_asymm_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_h = 3
        kernel_w = 5 # Asymmetric kernel
        width = 64
        height = 32  # Asymmetric input
        stride = 1
        padding = 0
        dilation = 1
        groups = 1
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_h, kernel_w),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv2d(
            input_cpu,
            weight_cpu,
            bias_cpu,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_std_2d_asymm_inp_asymm_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_57_conv_trans_2d_sq_inp_sq_mlu(self):
        batch_size = 16
        in_channels = 32
        out_channels = 64
        kernel_size = 3 # sq kernel
        height_in = 32
        width_in = 32   # sq inp
        stride = (1, 1)
        padding = (0, 0)
        output_padding = (0, 0)
        dilation = (1, 1)
        groups = 1
        bias = False
        x_cpu = torch.randn(batch_size, in_channels, height_in, width_in)
        x_mlu = x_cpu.to("mlu")

        conv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size),
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        # Copy the initialized parameters
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None

        weight_mlu = weight_cpu.to("mlu")
        result_cpu = F.conv_transpose2d(
        x_cpu,
        weight_cpu,
        bias_cpu,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=dilation,
        groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_transposed_2d_sq_inp_sq_mlu(
        x_mlu,
        weight_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_58_conv_trans_3d_asymm_inp_asymm_mlu(self):
        # Constants for default arguments
        batch_size = 4
        in_channels = 8
        out_channels = 4
        kernel_size = (3, 5, 7)  # Asymmetric kernel size
        depth_in = 4
        height_in = 8
        width_in = 16
        stride = (1, 1, 1)
        padding = (0, 0, 0)
        output_padding = (0, 0, 0)
        groups = 1
        bias = True

        x_cpu = torch.randn(batch_size, in_channels, depth_in, height_in, width_in)
        x_mlu = x_cpu.to("mlu")
        conv = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv_transpose3d(
            x_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_3d_asymm_inp_asymm_mlu(x_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_59_conv_std_3d_asymm_inp_sq_mlu(self): 
        batch_size = 1
        in_channels = 1
        out_channels = 1
        input_depth = 4
        input_height = 5
        input_width = 6

        kernel_depth = 3
        kernel_height = 3
        kernel_width = 3

        stride_d, stride_h, stride_w = 1, 1, 1
        padding_d, padding_h, padding_w = 1, 1, 1

        input_cpu = torch.randn(batch_size, in_channels, input_depth, input_height, input_width)
        weight_cpu = torch.randn(out_channels, in_channels, kernel_depth, kernel_height, kernel_width)
        input_mlu = input_cpu.to("mlu")
        weight_mlu = weight_cpu.to("mlu")

        result_cpu = F.conv3d(
            input_cpu,
            weight_cpu,
            stride=(stride_d, stride_h, stride_w),
            padding=(padding_d, padding_h, padding_w)
        )
        result_mlu = mlu_custom_ext.ops.conv_std_3d_asymm_inp_sq_mlu(input_mlu, weight_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_60_conv_std_3d_sq_inp_asymm_mlu(self):
        batch_size = 2
        in_channels = 3
        out_channels = 4

        depth_in = 5
        height_in = 5
        width_in = 5

        kernel_d = 3
        kernel_h = 3
        kernel_w = 3

        stride_d = 2
        stride_h = 2
        stride_w = 2

        padding_d = 1
        padding_h = 2
        padding_w = 1

        dilation_d = 1
        dilation_h = 1
        dilation_w = 1

        groups = 1

        input_cpu = torch.randn(batch_size, in_channels, depth_in, height_in, width_in)
        weight_cpu = torch.randn(out_channels, in_channels // groups, kernel_d, kernel_h, kernel_w)
        bias_cpu = torch.randn(out_channels)
        input_mlu = input_cpu.to("mlu")
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv3d(
                input_cpu,
                weight_cpu,
                bias=bias_cpu,
                stride=(stride_d, stride_h, stride_w),
                padding=(padding_d, padding_h, padding_w),
                dilation=(dilation_d, dilation_h, dilation_w),
                groups=groups
            )
        result_mlu = mlu_custom_ext.ops.conv_std_3d_sq_inp_asymm_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_61_conv_trans_3d_sq_inp_sq_mlu(self):
        # Constants for default arguments
        batch_size = 4
        in_channels = 8
        out_channels = 4
        kernel_size = (3, 3, 3) 
        depth_in = 8
        height_in = 8
        width_in = 8
        stride = (1, 1, 1)
        padding = (0, 0, 0)
        output_padding = (0, 0, 0)
        groups = 1
        bias = True

        x_cpu = torch.randn(batch_size, in_channels, depth_in, height_in, width_in)
        x_mlu = x_cpu.to("mlu")
        conv = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv_transpose3d(
            x_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_3d_sq_inp_sq_mlu(x_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_62_conv_std_2d_sq_inp_asymm_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_h = 3
        kernel_w = 5 # Asymmetric kernel
        width = 64
        height = 64  # sq input
        stride = 1
        padding = 0
        dilation = 1
        groups = 1
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_h, kernel_w),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv2d(
            input_cpu,
            weight_cpu,
            bias_cpu,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_std_2d_sq_inp_asymm_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_63_conv_std_2d_sq_inp_sq_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_size = 3 # sq kernel
        width = 64
        height = 64  # sq input
        stride = 1
        padding = 0
        dilation = 1
        groups = 1
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv2d(
            input_cpu,
            weight_cpu,
            bias_cpu,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_std_2d_sq_inp_sq_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_64_conv_trans_1d_mlu(self):
        batch_size = 16
        in_channels = 64
        out_channels = 3
        kernel_size = 3
        length = 128
        stride = 1
        padding = 0
        output_padding = 0
        groups = 1
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, length)
        input_mlu = input_cpu.to("mlu")

        conv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
        )

        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv_transpose1d(
            input_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_1d_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_65_conv_trans_2d_sq_inp_asymm_mlu(self):
        batch_size = 16
        in_channels = 32
        out_channels = 64
        kernel_size = (3, 5)
        height_in = 32
        width_in = 32 # sq inp
        stride = (1, 1)
        padding = (0, 0)
        output_padding = (0, 0)
        dilation = (1, 1)
        groups = 1
        bias = False
        x_cpu = torch.randn(batch_size, in_channels, height_in, width_in)
        x_mlu = x_cpu.to("mlu")

        conv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        # Copy the initialized parameters
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None

        weight_mlu = weight_cpu.to("mlu")
        result_cpu = F.conv_transpose2d(
        x_cpu,
        weight_cpu,
        bias_cpu,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=dilation,
        groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_transposed_2d_sq_inp_asymm_mlu(
        x_mlu,
        weight_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_66_conv_std_3d_asymm_inp_asymm_mlu(self):
        batch_size = 2
        in_channels = 3
        out_channels = 4

        depth_in = 7
        height_in = 8
        width_in = 9

        kernel_d = 3
        kernel_h = 3
        kernel_w = 3

        stride_d = 2
        stride_h = 2
        stride_w = 2

        padding_d = 1
        padding_h = 2
        padding_w = 1

        dilation_d = 1
        dilation_h = 1
        dilation_w = 1

        groups = 1

        input_cpu = torch.randn(batch_size, in_channels, depth_in, height_in, width_in)
        weight_cpu = torch.randn(out_channels, in_channels // groups, kernel_d, kernel_h, kernel_w)
        bias_cpu = torch.randn(out_channels)
        input_mlu = input_cpu.to("mlu")
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv3d(
                input_cpu,
                weight_cpu,
                bias=bias_cpu,
                stride=(stride_d, stride_h, stride_w),
                padding=(padding_d, padding_h, padding_w),
                dilation=(dilation_d, dilation_h, dilation_w),
                groups=groups
            )
        result_mlu = mlu_custom_ext.ops.conv_std_3d_asymm_inp_asymm_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_67_conv_std_1d_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_size = 3
        length = 512
        stride = 1
        padding = 0
        dilation = 1
        groups = 1
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, length)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv1d(
            input_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_std_1d_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_68_conv_trans_3d_sq_inp_asymm_mlu(self):
        # Constants for default arguments
        batch_size = 4
        in_channels = 8
        out_channels = 4
        kernel_size = (3, 5, 7) 
        depth_in = 8
        height_in = 8
        width_in = 8
        stride = (1, 1, 1)
        padding = (0, 0, 0)
        output_padding = (0, 0, 0)
        groups = 1
        bias = True

        x_cpu = torch.randn(batch_size, in_channels, depth_in, height_in, width_in)
        x_mlu = x_cpu.to("mlu")
        conv = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv_transpose3d(
            x_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_3d_sq_inp_asymm_mlu(x_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_69_conv_trans_2d_asymm_inp_asymm_mlu(self):
        batch_size = 16
        in_channels = 32
        out_channels = 64
        kernel_size = (3, 5)
        height_in = 16
        width_in = 32
        stride = (1, 1)
        padding = (0, 0)
        output_padding = (0, 0)
        dilation = (1, 1)
        groups = 1
        bias = False
        x_cpu = torch.randn(batch_size, in_channels, height_in, width_in)
        x_mlu = x_cpu.to("mlu")

        conv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        # Copy the initialized parameters
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None

        weight_mlu = weight_cpu.to("mlu")
        result_cpu = F.conv_transpose2d(
        x_cpu,
        weight_cpu,
        bias_cpu,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=dilation,
        groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_transposed_2d_asymm_inp_asymm_mlu(
        x_mlu,
        weight_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_70_conv_trans_3d_asymm_inp_sq_mlu(self):
        # Constants for default arguments
        batch_size = 4
        in_channels = 8
        out_channels = 4
        kernel_size = (3, 3, 3)
        depth_in = 4
        height_in = 8
        width_in = 16
        stride = (1, 1, 1)
        padding = (0, 0, 0)
        output_padding = (0, 0, 0)
        groups = 1
        bias = True

        x_cpu = torch.randn(batch_size, in_channels, depth_in, height_in, width_in)
        x_mlu = x_cpu.to("mlu")
        conv = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv_transpose3d(
            x_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_3d_asymm_inp_sq_mlu(x_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_71_conv_trans_2d_asymm_inp_sq_mlu(self):
        batch_size = 16
        in_channels = 32
        out_channels = 64
        kernel_size = 3 # sq kernel
        height_in = 16
        width_in = 32
        stride = (1, 1)
        padding = (0, 0)
        output_padding = (0, 0)
        dilation = (1, 1)
        groups = 1
        bias = False
        x_cpu = torch.randn(batch_size, in_channels, height_in, width_in)
        x_mlu = x_cpu.to("mlu")

        conv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size),
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        # Copy the initialized parameters
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None

        weight_mlu = weight_cpu.to("mlu")
        result_cpu = F.conv_transpose2d(
        x_cpu,
        weight_cpu,
        bias_cpu,
        stride=stride,
        padding=padding,
        output_padding=output_padding,
        dilation=dilation,
        groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_transposed_2d_asymm_inp_sq_mlu(
        x_mlu,
        weight_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_72_conv_trans_3d_asymm_inp_asymm_spg_mlu(self):
        # Constants for default arguments
        batch_size = 4
        in_channels = 8
        out_channels = 4
        kernel_size = (3, 5, 7)  # Asymmetric kernel size
        depth_in = 4
        height_in = 8
        width_in = 16
        stride = (2, 2, 2)
        padding = (1, 2, 3)
        output_padding = (1, 1, 1)
        groups = 1
        bias = True

        x_cpu = torch.randn(batch_size, in_channels, depth_in, height_in, width_in)
        x_mlu = x_cpu.to("mlu")
        conv = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv_transpose3d(
            x_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_3d_asymm_inp_asymm_spg_mlu(x_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_73_conv_trans_3d_asymm_inp_sq_spg_mlu(self):
        # Constants for default arguments
        batch_size = 4
        in_channels = 8
        out_channels = 4
        kernel_size = (3, 3, 3) 
        depth_in = 4
        height_in = 8
        width_in = 16
        stride = (2, 2, 2)
        padding = (2, 2, 2)
        output_padding = (1, 1, 1)
        groups = 1
        bias = True

        x_cpu = torch.randn(batch_size, in_channels, depth_in, height_in, width_in)
        x_mlu = x_cpu.to("mlu")
        conv = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv_transpose3d(
            x_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_3d_asymm_inp_sq_spg_mlu(x_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_74_conv_trans_1d_d_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_size = 5
        length = 256
        stride = 1
        padding = 0
        dilation = 3
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, length)
        input_mlu = input_cpu.to("mlu")

        conv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )

        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv_transpose1d(
            input_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride, padding=padding, dilation=dilation
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_1d_d_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_75_conv_trans_2d_asymm_inp_asymm_sgpd_mlu(self):
        batch_size = 16
        in_channels = 32
        out_channels = 64
        kernel_size = (3, 5)
        height = 64
        width = 64
        stride = (1, 1)
        padding = (1, 2)
        bias = False
        x_cpu = torch.randn(batch_size, in_channels, height, width)
        x_mlu = x_cpu.to("mlu")

        conv_transpose2d = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )

        # Copy the initialized parameters
        weight_cpu = conv_transpose2d.weight.clone()
        bias_cpu = conv_transpose2d.bias.clone() if bias else None

        weight_mlu = weight_cpu.to("mlu")
        result_cpu = F.conv_transpose2d(x_cpu, weight_cpu, bias=bias_cpu, stride=stride, padding=padding)
        result_mlu = mlu_custom_ext.ops.conv_trans_2d_asymm_inp_asymm_sgpd_mlu(
        x_mlu,
        weight_mlu
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_76_conv_std_1d_ds_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_size = 3
        length = 256
        stride = 3
        dilation = 4
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, length)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            bias=bias,
        )

        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv1d(
            input_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride, dilation=dilation
        )
        result_mlu = mlu_custom_ext.ops.conv_std_1d_ds_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_77_conv_trans_3d_sq_inp_sq_pds_mlu(self):
        # Constants for default arguments
        batch_size = 4
        in_channels = 8
        out_channels = 4
        kernel_size = (3, 3, 3) 
        depth_in = 8
        height_in = 8
        width_in = 8
        stride = (2, 2, 2)
        padding = (1, 1, 1)
        output_padding = (1, 1, 1)
        groups = 1
        bias = True

        x_cpu = torch.randn(batch_size, in_channels, depth_in, height_in, width_in)
        x_mlu = x_cpu.to("mlu")
        conv = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv_transpose3d(
            x_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_3d_sq_inp_sq_pds_mlu(x_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_78_conv_trans_2d_asymm_inp_asymm_p_mlu(self):
        batch_size = 16
        in_channels = 32
        out_channels = 64
        kernel_size = (3, 5)
        height = 64
        width = 64
        stride = (1, 1)
        padding = (1, 2)
        bias = False
        x_cpu = torch.randn(batch_size, in_channels, height, width)
        x_mlu = x_cpu.to("mlu")

        conv_transpose2d = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )

        # Copy the initialized parameters
        weight_cpu = conv_transpose2d.weight.clone()
        bias_cpu = conv_transpose2d.bias.clone() if bias else None

        weight_mlu = weight_cpu.to("mlu")
        result_cpu = F.conv_transpose2d(x_cpu, weight_cpu, bias=bias_cpu, stride=stride, padding=padding)
        result_mlu = mlu_custom_ext.ops.conv_transposed_2d_asymm_inp_asymm_padded_mlu(
        x_mlu,
        weight_mlu
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_79_conv_trans_1d_asymm_inp_sq_psd_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_size = 5
        length = 256
        stride = 2
        padding = 1
        dilation = 2
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, length)
        input_mlu = input_cpu.to("mlu")

        conv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )

        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone()
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv_transpose1d(
            input_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=stride, padding=padding, dilation=dilation
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_1d_asymm_inp_sq_psd_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_80_conv_std_2d_sq_inp_asymm_dp_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_h = 3
        kernel_w = 5 # Asymmetric kernel
        width = 64
        height = 64  # sq input
        stride = 1
        padding = 1
        dilation = 2
        groups = 1
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_h, kernel_w),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv2d(
            input_cpu,
            weight_cpu,
            bias_cpu,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        result_mlu = mlu_custom_ext.ops.conv_std_2d_sq_inp_asymm_dp_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_81_conv_trans_2d_asymm_inp_sq_dps_mlu(self):
        batch_size = 4
        in_channels = 8
        out_channels = 16
        kernel_size = 3
        height_in = 64
        width_in = 128
        stride = 5
        padding = 1
        dilation = 2
        bias = True
        x_cpu = torch.randn(batch_size, in_channels, height_in, width_in)
        x_mlu = x_cpu.to("mlu")

        conv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )

        # Copy the initialized parameters
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None

        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")
        result_cpu = F.conv_transpose2d(
        x_cpu,
        weight_cpu,
        bias_cpu,
        stride=stride,
        padding=padding,
        dilation=dilation,
        )
        result_mlu = mlu_custom_ext.ops.conv_trans_2d_asymm_inp_sq_dps_mlu(
        x_mlu,
        weight_mlu,
        bias_mlu
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_82_conv_depthwise_2d_sq_inp_sq_mlu(self):
        batch_size = 16
        in_channels = 3
        kernel_size = 3
        width = 64
        height = 64
        stride = 1
        padding = 0
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv2d(input_cpu, weight_cpu, bias_cpu, stride=stride, padding=padding, groups=in_channels)
        result_mlu = mlu_custom_ext.ops.conv_depthwise_2d_sq_inp_sq_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_83_conv_depthwise_2d_sq_inp_asymm_mlu(self):
        batch_size = 16
        in_channels = 3
        kernel_size = 3
        width = 64
        height = 64
        stride = 1
        padding = 0
        dilation = 1
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(kernel_size, 1),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv2d(input_cpu, weight_cpu, bias_cpu, stride=stride, padding=padding, dilation=dilation, groups=in_channels)
        result_mlu = mlu_custom_ext.ops.conv_depthwise_2d_sq_inp_asymm_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_84_conv_depthwise_2d_asymm_inp_sq_mlu(self):
        batch_size = 16
        in_channels = 3
        kernel_size = 3
        width = 32
        height = 64
        stride = 1
        padding = 0
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv2d(input_cpu, weight_cpu, bias_cpu, stride=stride, padding=padding, groups=in_channels)
        result_mlu = mlu_custom_ext.ops.conv_depthwise_2d_asymm_inp_sq_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_85_conv_depthwise_2d_asymm_inp_asymm_mlu(self):
        batch_size = 16
        in_channels = 3
        kernel_size = 3
        width = 32
        height = 64
        stride = 1
        padding = 0
        dilation = 1
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(kernel_size, 1),
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv2d(input_cpu, weight_cpu, bias_cpu, stride=stride, padding=padding, dilation=dilation, groups=in_channels)
        result_mlu = mlu_custom_ext.ops.conv_depthwise_2d_asymm_inp_asymm_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_86_conv_depthwise_separable_2d_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_size = 3
        width = 64
        height = 64
        stride = 1
        padding = 0
        dilation = 1
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
        )
        pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

        depthwise_weight_cpu = depthwise.weight.clone()
        depthwise_bias_cpu = depthwise.bias.clone() if bias else None
        depthwise_weight_mlu = depthwise_weight_cpu.to("mlu")
        depthwise_bias_mlu = depthwise_bias_cpu.to("mlu")

        pointwise_weight_cpu = pointwise.weight.clone()
        pointwise_bias_cpu = pointwise.bias.clone() if bias else None
        pointwise_weight_mlu = pointwise_weight_cpu.to("mlu")
        pointwise_bias_mlu = pointwise_bias_cpu.to("mlu")

        result_cpu = F.conv2d(
            input_cpu,
            depthwise_weight_cpu,
            bias=depthwise_bias_cpu,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=depthwise_weight_cpu.shape[0],
        )
        result_cpu = F.conv2d(result_cpu, pointwise_weight_cpu, bias=pointwise_bias_cpu)
        result_mlu = mlu_custom_ext.ops.conv_depthwise_separable_2d_mlu(input_mlu, depthwise_weight_mlu, pointwise_weight_mlu, depthwise_bias_mlu, pointwise_bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)
    
    def test_87_conv_pointwise_2d_mlu(self):
        batch_size = 16
        in_channels = 3
        out_channels = 64
        kernel_size = 1
        width = 64
        height = 64
        padding = 0
        bias = True

        input_cpu = torch.randn(batch_size, in_channels, height, width)
        input_mlu = input_cpu.to("mlu")

        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias,
        )
        weight_cpu = conv.weight.clone()
        bias_cpu = conv.bias.clone() if bias else None
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")

        result_cpu = F.conv2d(
            input_cpu,
            weight_cpu,
            bias=bias_cpu,
            stride=(1, 1), padding=(0, 0)
        )
        result_mlu = mlu_custom_ext.ops.conv_pointwise_2d_mlu(input_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu.detach(), decimal=3)

    def test_88_new_gelu_mlu(self):

        batch_size = 2000
        dim = 2000
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = (
        0.5
        * x_cpu
        * (
        1.0
        + torch.tanh(math.sqrt(2.0 / math.pi) * (x_cpu + 0.044715 * torch.pow(x_cpu, 3.0)))
        )
        )
        result_mlu = mlu_custom_ext.ops.new_gelu_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_89_scan_mlu(self):

        batch_size = 128
        # input_shape = (512,)  # Example shape (arbitrary)
        input_shape = (512,)
        dim = 1
        x_cpu = torch.randn(batch_size, *input_shape)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.cumsum(x_cpu, dim=dim)
        result_mlu = mlu_custom_ext.ops.scan_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_90_cumprod_mlu(self):

        batch_size = 128
        input_shape = (512,)
        dim = 1
        x_cpu = torch.randn(batch_size, *input_shape)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.cumprod(x_cpu, dim=dim)
        result_mlu = mlu_custom_ext.ops.cumprod_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_91_reverse_cumsum_mlu(self):
        batch_size = 128
        input_shape = (512,)
        dim = 1
        x_cpu = torch.randn(batch_size, *input_shape)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.cumsum(x_cpu.flip(dim), dim=dim).flip(dim)
        result_mlu = mlu_custom_ext.ops.reverse_cumsum_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_92_cumsum_exclusive_mlu(self):
        batch_size = 128
        input_shape = (512,)
        dim = 1
        x_cpu = torch.randn(batch_size, *input_shape)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.cumsum(x_cpu.flip(dim), dim=dim).flip(dim)
        result_mlu = mlu_custom_ext.ops.cumsum_exclusive_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_93_masked_cumsum_mlu(self):
        batch_size = 128
        input_shape = (512,)
        dim = 1
        x_cpu = torch.randn(batch_size, *input_shape)
        mask_cpu = torch.randint(0, 2, x_cpu.shape).bool()  # Random boolean mask
        x_mlu = x_cpu.to("mlu")
        mask_mlu = mask_cpu.to("mlu")
        result_cpu = torch.cumsum(x_cpu * mask_cpu, dim=dim)
        result_mlu = mlu_custom_ext.ops.masked_cumsum_mlu(x_mlu, mask_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_94_mse_mlu(self):

        batch_size = 128
        input_shape = (512,)
        dim = 1
        predictions_cpu = torch.randn(batch_size, *input_shape)
        targets_cpu = torch.randn(batch_size, *input_shape)
        predictions_mlu = predictions_cpu.to("mlu")
        targets_mlu = targets_cpu.to("mlu")
        result_cpu = F.mse_loss(predictions_cpu, targets_cpu, reduction="mean")
        result_mlu = mlu_custom_ext.ops.mse_mlu(predictions_mlu, targets_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_95_cross_entropy_loss_mlu(self):
        batch_size = 4096
        num_classes = 10
        input_shape = (num_classes,)  # Output for each class
        
        predictions_cpu = torch.randn(batch_size, *input_shape)
        targets_cpu_long = torch.randint(0, num_classes, (batch_size,), dtype=torch.long)
        targets_cpu_int32 = targets_cpu_long.to(torch.int32)
        predictions_mlu = predictions_cpu.to("mlu")
        targets_mlu = targets_cpu_int32.to("mlu")
        result_cpu = F.cross_entropy(predictions_cpu, targets_cpu_long)
        result_mlu = mlu_custom_ext.ops.cross_entropy_mlu(predictions_mlu, targets_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_96_huber_loss_mlu(self):
        batch_size = 128
        input_shape = (512,)
        predictions_cpu = torch.randn(batch_size, *input_shape)
        targets_cpu = torch.randn(batch_size, *input_shape)
        predictions_mlu = predictions_cpu.to("mlu")
        targets_mlu = targets_cpu.to("mlu")
        result_cpu = F.smooth_l1_loss(predictions_cpu, targets_cpu)
        result_mlu = mlu_custom_ext.ops.smooth_l1_loss_mlu(predictions_mlu, targets_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_97_cosine_similarity_loss_mlu(self):

        batch_size = 128
        input_shape = (512,)
        dim = 1
        predictions_cpu = torch.randn(batch_size, *input_shape)
        targets_cpu = torch.randn(batch_size, *input_shape)
        predictions_mlu = predictions_cpu.to("mlu")
        targets_mlu = targets_cpu.to("mlu")
        cosine_sim = F.cosine_similarity(predictions_cpu, targets_cpu, dim=1)
        result_cpu = 1 - cosine_sim
        result_mlu = mlu_custom_ext.ops.cosine_similarity_loss_mlu(predictions_mlu, targets_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_98_kldiv_loss_mlu(self):
        batch_size = 128
        input_shape = (512,)
        predictions_cpu = torch.randn(batch_size, *input_shape).softmax(dim=-1)
        log_predictions_cpu = torch.log(predictions_cpu)
        targets_cpu = torch.randn(batch_size, *input_shape).softmax(dim=-1)
        log_predictions_mlu = log_predictions_cpu.to("mlu")
        targets_mlu = targets_cpu.to("mlu")
        result_cpu = F.kl_div(log_predictions_cpu, targets_cpu, reduction="batchmean")
        result_mlu = mlu_custom_ext.ops.kl_div_mlu(log_predictions_mlu, targets_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_99_triplet_margin_loss_mlu(self):

        batch_size = 128
        input_shape = (4096,)
        dim = 1
        margin = 1.0
        anchor_cpu = torch.randn(batch_size, *input_shape)
        positive_cpu = torch.randn(batch_size, *input_shape)
        negative_cpu = torch.randn(batch_size, *input_shape)
        anchor_mlu = anchor_cpu.to("mlu")
        positive_mlu = positive_cpu.to("mlu")
        negative_mlu = negative_cpu.to("mlu")
        result_cpu = F.triplet_margin_loss(anchor_cpu, positive_cpu, negative_cpu, margin=margin)
        result_mlu = mlu_custom_ext.ops.triplet_margin_loss_mlu(anchor_mlu, positive_mlu, negative_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_100_hinge_loss_mlu(self):
        batch_size = 128
        input_shape = (512,)

        predictions_cpu = torch.randn(batch_size, *input_shape)
        targets_cpu = torch.randint(0, 2, (batch_size, *input_shape)).float() * 2 - 1
        predictions_mlu = predictions_cpu.to("mlu")
        targets_mlu = targets_cpu.to("mlu")

        result_cpu = torch.mean(torch.clamp(1 - predictions_cpu * targets_cpu, min=0))
        result_mlu = mlu_custom_ext.ops.hinge_loss_mlu(predictions_mlu, targets_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

def my_test_suite():  
    suite = unittest.TestSuite()  
    suite.addTest(TestMLU('test_1_matrix_multiply_mlu'))
    suite.addTest(TestMLU('test_2_matmul_2_mlu'))
    suite.addTest(TestMLU('test_3_batched_matmul_mlu'))
    suite.addTest(TestMLU('test_4_matvec_mul_mlu'))
    suite.addTest(TestMLU('test_5_matrix_scalar_mul_mlu'))
    suite.addTest(TestMLU('test_6_matmul_3_mlu'))
    suite.addTest(TestMLU('test_7_matmul_4_mlu'))
    suite.addTest(TestMLU('test_8_matmul_5_mlu'))
    suite.addTest(TestMLU('test_9_tall_skinny_matmul_mlu'))
    suite.addTest(TestMLU('test_10_tensor_matmul_3d_mlu'))
    suite.addTest(TestMLU('test_11_tensor_matrix_multiply_mlu'))
    suite.addTest(TestMLU('test_12_matmul_diag_mat_mlu'))
    suite.addTest(TestMLU('test_13_symmetric_matmul_mlu'))
    suite.addTest(TestMLU('test_14_matmul_upper_tri_mlu'))
    suite.addTest(TestMLU('test_15_lower_tri_mlu'))
    suite.addTest(TestMLU('test_16_matmul_6_mlu'))
    suite.addTest(TestMLU('test_17_matmul_7_mlu'))
    suite.addTest(TestMLU('test_18_matmul_8_mlu'))
    suite.addTest(TestMLU('test_19_relu_mlu'))
    suite.addTest(TestMLU('test_20_leaky_relu_mlu'))
    suite.addTest(TestMLU('test_21_sigmoid_mlu'))
    suite.addTest(TestMLU('test_22_tanh_mlu'))
    suite.addTest(TestMLU('test_23_softmax_mlu'))
    suite.addTest(TestMLU('test_24_log_softmax_mlu'))
    suite.addTest(TestMLU('test_25_swish_mlu'))
    suite.addTest(TestMLU('test_26_gelu_mlu'))
    suite.addTest(TestMLU('test_27_selu_forward_mlu'))
    suite.addTest(TestMLU('test_28_hardsigmoid_mlu'))
    suite.addTest(TestMLU('test_29_softplus_mlu'))
    suite.addTest(TestMLU('test_30_softsign_mlu'))
    suite.addTest(TestMLU('test_31_elu_forward_mlu'))
    suite.addTest(TestMLU('test_32_hard_tanh_mlu'))
    suite.addTest(TestMLU('test_33_batch_norm_mlu'))
    suite.addTest(TestMLU('test_34_instance_norm_mlu'))
    suite.addTest(TestMLU('test_35_group_norm_mlu'))
    suite.addTest(TestMLU('test_36_rms_norm_mlu'))
    suite.addTest(TestMLU('test_37_forbenius_mlu'))
    suite.addTest(TestMLU('test_38_l1_norm_mlu'))
    suite.addTest(TestMLU('test_39_l2_normalize_mlu'))
    suite.addTest(TestMLU('test_40_layer_norm_mlu'))
    suite.addTest(TestMLU('test_41_maxpool1d_mlu_forward'))
    suite.addTest(TestMLU('test_42_max_pooling_2d_mlu'))
    suite.addTest(TestMLU('test_43_max_pooling_3d_mlu'))
    suite.addTest(TestMLU('test_44_avg_pooling_1d_mlu'))
    suite.addTest(TestMLU('test_45_avg_pooling_2d_mlu'))
    suite.addTest(TestMLU('test_46_avg_pooling_3d_mlu'))
    suite.addTest(TestMLU('test_47_sum_reduction_mlu'))
    suite.addTest(TestMLU('test_48_mean_reduction_mlu'))
    suite.addTest(TestMLU('test_49_max_reduction_mlu'))
    suite.addTest(TestMLU('test_50_product_reduction_mlu'))
    suite.addTest(TestMLU('test_51_argmax_mlu'))
    suite.addTest(TestMLU('test_52_argmin_mlu'))
    suite.addTest(TestMLU('test_53_min_reduction_mlu'))
    suite.addTest(TestMLU('test_54_conv_standard_3d_sq_inp_sq_mlu'))
    suite.addTest(TestMLU('test_55_conv_std_2d_asymm_inp_sq_mlu'))
    suite.addTest(TestMLU('test_56_conv_std_2d_asymm_inp_asymm_mlu'))
    suite.addTest(TestMLU('test_57_conv_trans_2d_sq_inp_sq_mlu'))
    suite.addTest(TestMLU('test_58_conv_trans_3d_asymm_inp_asymm_mlu'))
    suite.addTest(TestMLU('test_59_conv_std_3d_asymm_inp_sq_mlu'))
    suite.addTest(TestMLU('test_60_conv_std_3d_sq_inp_asymm_mlu'))
    suite.addTest(TestMLU('test_61_conv_trans_3d_sq_inp_sq_mlu'))
    suite.addTest(TestMLU('test_62_conv_std_2d_sq_inp_asymm_mlu'))
    suite.addTest(TestMLU('test_63_conv_std_2d_sq_inp_sq_mlu'))
    suite.addTest(TestMLU('test_64_conv_trans_1d_mlu'))
    suite.addTest(TestMLU('test_65_conv_trans_2d_sq_inp_asymm_mlu'))
    suite.addTest(TestMLU('test_66_conv_std_3d_asymm_inp_asymm_mlu'))
    suite.addTest(TestMLU('test_67_conv_std_1d_mlu'))
    suite.addTest(TestMLU('test_68_conv_trans_3d_sq_inp_asymm_mlu'))
    suite.addTest(TestMLU('test_69_conv_trans_2d_asymm_inp_asymm_mlu'))
    suite.addTest(TestMLU('test_70_conv_trans_3d_asymm_inp_sq_mlu'))
    suite.addTest(TestMLU('test_71_conv_trans_2d_asymm_inp_sq_mlu'))
    suite.addTest(TestMLU('test_72_conv_trans_3d_asymm_inp_asymm_spg_mlu'))
    suite.addTest(TestMLU('test_73_conv_trans_3d_asymm_inp_sq_spg_mlu'))
    suite.addTest(TestMLU('test_74_conv_trans_1d_d_mlu'))
    suite.addTest(TestMLU('test_75_conv_trans_2d_asymm_inp_asymm_sgpd_mlu'))
    suite.addTest(TestMLU('test_76_conv_std_1d_ds_mlu'))
    suite.addTest(TestMLU('test_77_conv_trans_3d_sq_inp_sq_pds_mlu'))
    suite.addTest(TestMLU('test_78_conv_trans_2d_asymm_inp_asymm_p_mlu'))
    suite.addTest(TestMLU('test_79_conv_trans_1d_asymm_inp_sq_psd_mlu'))
    suite.addTest(TestMLU('test_80_conv_std_2d_sq_inp_asymm_dp_mlu'))
    suite.addTest(TestMLU('test_81_conv_trans_2d_asymm_inp_sq_dps_mlu'))
    suite.addTest(TestMLU('test_82_conv_depthwise_2d_sq_inp_sq_mlu'))
    suite.addTest(TestMLU('test_83_conv_depthwise_2d_sq_inp_asymm_mlu'))
    suite.addTest(TestMLU('test_84_conv_depthwise_2d_asymm_inp_sq_mlu'))
    suite.addTest(TestMLU('test_85_conv_depthwise_2d_asymm_inp_asymm_mlu'))
    suite.addTest(TestMLU('test_86_conv_depthwise_separable_2d_mlu'))
    suite.addTest(TestMLU('test_87_conv_pointwise_2d_mlu'))
    suite.addTest(TestMLU('test_88_new_gelu_mlu'))
    suite.addTest(TestMLU('test_89_scan_mlu'))
    suite.addTest(TestMLU('test_90_cumprod_mlu'))
    suite.addTest(TestMLU('test_91_reverse_cumsum_mlu'))
    suite.addTest(TestMLU('test_92_cumsum_exclusive_mlu'))
    suite.addTest(TestMLU('test_93_masked_cumsum_mlu'))
    suite.addTest(TestMLU('test_94_mse_mlu'))
    suite.addTest(TestMLU('test_95_cross_entropy_loss_mlu'))
    suite.addTest(TestMLU('test_96_huber_loss_mlu'))
    suite.addTest(TestMLU('test_97_cosine_similarity_loss_mlu'))
    suite.addTest(TestMLU('test_98_kldiv_loss_mlu'))
    suite.addTest(TestMLU('test_99_triplet_margin_loss_mlu'))
    suite.addTest(TestMLU('test_100_hinge_loss_mlu'))
    return suite  

if __name__ == '__main__':  
    runner = unittest.TextTestRunner()  
    runner.run(my_test_suite())  
