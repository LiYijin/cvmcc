
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import torch_mlu
import copy
import mlu_custom_ext
import unittest

class TestMLU(unittest.TestCase):

    # FIXME: FAIL     
    def test_16_matmul_6_mlu(self):

        M = 1024
        K = 4096
        N = 2048
        A_cpu = torch.randn(K, M)
        B_cpu = torch.randn(K, N)
        A_mlu = A_cpu.T.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu.T, B_cpu)
        result_mlu = mlu_custom_ext.ops.matmul_6_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    # FIXME: FAIL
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

    # FIXME: ERROR
    def test_28_hardsigmoid_mlu(self):

        batch_size = 16
        # dim = 1024
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.hardsigmoid(x_cpu)
        result_mlu = mlu_custom_ext.ops.hardsigmoid_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)
    
    # FIXME: FAIL
    def test_2_matmul_2_mlu(self):

        # M = 1024
        # K = 4096
        # N = 2048
        M = 256
        K = 1024
        N = 512
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(K, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.matmul_2_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    # FIXME: FAIL    
    def test_6_matmul_3_mlu(self):

        M = 256
        N = 256
        K = 1024
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(K, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.matmul_3_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)
    
    # FIXME: FAIL
    def test_7_matmul_4_mlu(self):

        # M = 1024
        # N = 1024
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

    # FIXME: ERROR
    def test_26_gelu_mlu(self):

        batch_size = 16
        # dim = 1024
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.gelu(x_cpu)
        result_mlu = mlu_custom_ext.ops.gelu_mlu(x_mlu)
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

    def test_50_product_reduction_mlu(self):

        batch_size = 16
        dim1 = 256
        dim2 = 256
        reduction_dim = 1
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.prod(x_cpu, dim=reduction_dim)
        result_mlu = mlu_custom_ext.ops.product_reduction_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    # FIXME: FAIL
    def test_17_matmul_7_mlu(self):

        M = 1024
        K = 4096
        N = 2048
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(N, K)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.T.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu.T)
        result_mlu = mlu_custom_ext.ops.matmul_7_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_22_tanh_mlu(self):

        batch_size = 16
        # dim = 1024
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.tanh(x_cpu)
        result_mlu = mlu_custom_ext.ops.tanh_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_29_softplus_mlu(self):

        batch_size = 16
        # dim = 1024
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.softplus(x_cpu)
        result_mlu = mlu_custom_ext.ops.softplus_mlu(x_mlu)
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
    
    # FIXME: FAIL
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

    # FIXME: FAIL
    def test_23_softmax_mlu(self):

        batch_size = 16
        # dim = 1024
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.softmax(x_cpu, dim=1)
        result_mlu = mlu_custom_ext.ops.softmax_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_47_sum_reduction_mlu(self):

        batch_size = 16
        dim1 = 256
        dim2 = 256
        reduce_dim = 1
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.sum(x_cpu, dim=reduce_dim, keepdim=True)
        result_mlu = mlu_custom_ext.ops.sum_reduction_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    # FIXME: FAIL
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

    # FIXME: ERROR
    def test_39_l2_normalize_mlu(self):

        batch_size = 16
        # dim = 1024
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.normalize(x_cpu, p=2, dim=1)
        result_mlu = mlu_custom_ext.ops.l2_normalize_mlu(x_mlu)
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

    # FIXME: FAIL
    def test_8_matmul_5_mlu(self):

        M = 256
        N = 256
        # K = 1024
        K = 4096
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(K, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.matmul_5_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_19_relu_mlu(self):

        batch_size = 16
        # dim = 1024
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.relu(x_cpu)
        result_mlu = mlu_custom_ext.ops.relu_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_27_selu_forward_mlu(self):

        batch_size = 16
        # dim = 1024
        dim = 4096
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.selu(x_cpu)
        result_mlu = mlu_custom_ext.ops.selu_forward_mlu(x_mlu)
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

    # FIXME: ERROR
    def test_99_triplet_margin_loss_mlu(self):

        batch_size = 128
        input_shape = (64,)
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

    def test_5_matrix_scalar_mul_mlu(self):

        # M = 1024
        # N = 4096
        M = 128
        N = 4096
        A_cpu = torch.randn(M, N)
        s_cpu = 3.14
        A_mlu = A_cpu.to("mlu")
        result_cpu = A_cpu * s_cpu
        result_mlu = mlu_custom_ext.ops.matrix_scalar_mul_mlu(A_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    # FIXME: FAIL
    def test_41_maxpool1d_mlu_forward(self):

        batch_size = 16
        features = 64
        sequence_length = 128
        kernel_size = 4
        stride = 2
        padding = 2
        dilation = 3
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

    # FIXME: FAIL
    def test_31_elu_forward_mlu(self):

        batch_size = 16
        # dim = 1024
        dim = 4096
        alpha = 1.0
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.elu(x_cpu, alpha=alpha)
        result_mlu = mlu_custom_ext.ops.elu_forward_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    # FIXME: FAIL
    def test_18_matmul_8_mlu(self):

        # M = 1024
        # K = 4096
        # N = 2048
        M = 256
        K = 1024
        N = 512
        A_cpu = torch.randn(K, M)
        B_cpu = torch.randn(N, K)
        A_mlu = A_cpu.T.to("mlu")
        B_mlu = B_cpu.T.to("mlu")
        result_cpu = torch.matmul(A_cpu.T, B_cpu.T)
        result_mlu = mlu_custom_ext.ops.matmul_8_mlu(A_mlu, B_mlu)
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

    # FIXME: ERROR
    def test_20_leaky_relu_mlu(self):

        batch_size = 16
        dim = 4096
        negative_slope = 0.01
        A_cpu = torch.randn(batch_size, dim)
        A_mlu = A_cpu.to("mlu")
        result_cpu = F.leaky_relu(A_cpu, negative_slope)
        result_mlu = mlu_custom_ext.ops.leaky_relu_mlu(A_mlu)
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

    def test_10_tensor_matmul_mlu(self):

        N = 16
        M = 128
        K = 64
        L = 32
        A_cpu = torch.randn(N, M, K)
        B_cpu = torch.randn(K, L)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.matmul(A_cpu, B_cpu)
        result_mlu = mlu_custom_ext.ops.tensor_matmul_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_12_diag_matmul_mlu(self):

        M = 4096
        N = 4096
        A_cpu = torch.randn(N)
        B_cpu = torch.randn(N, M)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.diag(A_cpu) @ B_cpu
        result_mlu = mlu_custom_ext.ops.diag_matmul_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_14_triu_matmul_mlu(self):

        N = 4096
        A_cpu = torch.triu(torch.randn(N, N))
        B_cpu = torch.triu(torch.randn(N, N))
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        result_cpu = torch.triu(torch.matmul(A_cpu, B_cpu))
        result_mlu = mlu_custom_ext.ops.triu_matmul_mlu(A_mlu, B_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_21_sigmoid_mlu_forward(self):

        batch_size = 16
        dim = 1024
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.sigmoid(x_cpu)
        result_mlu = mlu_custom_ext.ops.sigmoid_mlu_forward(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_25_swish_mlu(self):

        batch_size = 16
        dim = 1024
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = x_cpu * torch.sigmoid(x_cpu)
        result_mlu = mlu_custom_ext.ops.swish_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_30_softsign_mlu(self):

        batch_size = 16
        dim = 1024
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.softsign(x_cpu)
        result_mlu = mlu_custom_ext.ops.softsign_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_37_frobenius_norm_mlu(self):

        batch_size = 16
        features = 64
        dim1 = 256
        dim2 = 256
        x_cpu = torch.randn(batch_size, features, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        norm = torch.norm(x_cpu, p="fro")
        result_cpu = x_cpu / norm
        result_mlu = mlu_custom_ext.ops.frobenius_norm_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_38_l1_norm_mlu(self):

        batch_size = 16
        dim = 1024
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = x_cpu / torch.sum(torch.abs(x_cpu), dim=1, keepdim=True)
        result_mlu = mlu_custom_ext.ops.l1_norm_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_40_layer_norm_mlu(self):

        batch_size = 16
        features = 64
        dim1 = 256
        dim2 = 256
        x_cpu = torch.randn(batch_size, features, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        weight_cpu = torch.ones(batch_size, features, dim1, dim2)
        bias_cpu = torch.zeros(batch_size, features, dim1, dim2)
        weight_mlu = weight_cpu.to("mlu")
        bias_mlu = bias_cpu.to("mlu")
        # Get the normalized shape from the weight tensor
        normalized_shape = tuple(x_cpu.shape[-len(weight_cpu.shape) :])
        result_cpu = F.layer_norm(
        x_cpu, normalized_shape=normalized_shape, weight=weight_cpu, bias=bias_cpu, eps=1e-5
        )
        result_mlu = mlu_custom_ext.ops.layer_norm_mlu(x_mlu, weight_mlu, bias_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_51_argmax_dim1_mlu(self):

        batch_size = 16
        dim1 = 256
        dim2 = 256
        dim = 1
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.argmax(x_cpu, dim)
        result_mlu = mlu_custom_ext.ops.argmax_dim1_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_93_masked_cumsum_mlu(self):

        batch_size = 128
        input_shape = (512,)
        dim = 1
        x_cpu = torch.randn(batch_size, *input_shape)
        mask_cpu = torch.randint(0, 2, x.shape).bool()  # Random boolean mask
        x_mlu = x_cpu.to("mlu")
        mask_mlu = mask_cpu.to("mlu")
        result_cpu = torch.cumsum(x * mask_cpu, dim=dim)
        result_mlu = mlu_custom_ext.ops.masked_cumsum_mlu(x_mlu, mask_mlu, self.dim)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_95_cross_entropy_mlu(self):

        batch_size = 4096
        num_classes = 10
        input_shape = (num_classes,)  # Output for each class
        dim = 1
        predictions_cpu = torch.randn(batch_size, *input_shape)
        targets_cpu = torch.randint(0, num_classes, (batch_size,))
        predictions_mlu = predictions_cpu.to("mlu")
        targets_mlu = targets_cpu.to("mlu")
        result_cpu = F.cross_entropy(predictions_cpu, targets_cpu)
        result_mlu = mlu_custom_ext.ops.cross_entropy_mlu(predictions_mlu, targets_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_96_smooth_l1_loss_mlu(self):

        batch_size = 128
        input_shape = (4096,)
        dim = 1
        predictions_cpu = torch.randn(batch_size, *input_shape)
        targets_cpu = torch.randn(batch_size, *input_shape)
        predictions_mlu = predictions_cpu.to("mlu")
        targets_mlu = targets_cpu.to("mlu")
        result_cpu = F.smooth_l1_loss(predictions_cpu, targets_cpu)
        result_mlu = mlu_custom_ext.ops.smooth_l1_loss_mlu(predictions_mlu, targets_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_98_kl_div_mlu(self):

        batch_size = 128
        input_shape = (4096,)
        dim = 1
        predictions_cpu = torch.randn(batch_size, *input_shape).softmax(dim=-1)
        targets_cpu = torch.randn(batch_size, *input_shape).softmax(dim=-1)
        predictions_mlu = predictions_cpu.to("mlu")
        targets_mlu = targets_cpu.to("mlu")
        result_cpu = F.kl_div(torch.log(predictions_cpu), targets_cpu, reduction="batchmean")
        result_mlu = mlu_custom_ext.ops.kl_div_mlu(predictions_mlu, targets_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_24_log_softmax_mlu(self):

        batch_size = 16
        dim = 1024
        sm_dim = 1
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.log_softmax(x_cpu, dim=sm_dim)
        result_mlu = mlu_custom_ext.ops.log_softmax_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_32_hardtanh_mlu(self):

        batch_size = 16
        dim = 1024
        min_val = -1.0
        max_val = 1.0
        x_cpu = torch.randn(batch_size, dim)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.hardtanh(x_cpu, min_val=min_val, max_val=max_val)
        result_mlu = mlu_custom_ext.ops.hardtanh_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_33_batch_norm_mlu(self):

        batch_size = 16
        features = 64
        dim1 = 256
        dim2 = 256
        momentum = 0.1
        eps = 1e-5
        x_cpu = torch.randn(batch_size, features, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        weight_cpu = torch.ones(features)
        weight_mlu = weight_cpu.to("mlu")
        bias_cpu = torch.zeros(features)
        bias_mlu = bias_cpu.to("mlu")
        running_mean_cpu = torch.zeros(features)
        running_mean_mlu = running_mean_cpu.to("mlu")
        running_var_cpu = torch.ones(features)
        running_var_mlu = running_var_mlu.to("mlu")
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

    def test_36_rms_norm_mlu(self):

        batch_size = 16
        features = 64
        dim1 = 256
        dim2 = 256
        eps = 1e-5
        x_cpu = torch.randn(batch_size, features, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        rms = torch.sqrt(torch.mean(x_cpu**2, dim=1, keepdim=True) + eps)
        result_cpu = x_cpu / rms
        result_mlu = mlu_custom_ext.ops.rms_norm_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_42_max_pool2d_mlu(self):

        batch_size = 16
        channels = 32
        height = 128
        width = 128
        kernel_size = 2
        stride = 2
        padding = 1
        dilation = 3
        x_cpu = torch.randn(batch_size, channels, height, width)
        x_mlu = x_cpu.to("mlu")
        result_cpu = F.max_pool2d(
        x_cpu, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation
        )
        result_mlu = mlu_custom_ext.ops.max_pool2d_mlu(
        x_mlu
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_43_maxpool3d_mlu(self):

        batch_size = 16
        channels = 32
        dim1 = 64
        dim2 = 64
        dim3 = 64
        kernel_size = 3
        stride = 2
        padding = 1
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
        x_mlu
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_45_avg_pool2d_mlu_forward(self):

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
        x_mlu
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_48_mean_reduction_mlu(self):

        batch_size = 16
        dim1 = 256
        dim2 = 256
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.mean(x_cpu, dim=1)
        result_mlu = mlu_custom_ext.ops.mean_reduction_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_49_max_reduction_mlu(self):

        batch_size = 16
        dim1 = 256
        dim2 = 256
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.max(x_cpu, dim=1)[0]
        result_mlu = mlu_custom_ext.ops.max_reduction_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_52_argmin_mlu(self):

        batch_size = 16
        dim1 = 256
        dim2 = 256
        dim = 1
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.argmin(x_cpu, dim)
        result_mlu = mlu_custom_ext.ops.argmin_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_53_min_reduction_mlu(self):

        batch_size = 16
        dim1 = 256
        dim2 = 256
        x_cpu = torch.randn(batch_size, dim1, dim2)
        x_mlu = x_cpu.to("mlu")
        result_cpu = torch.min(x_cpu, dim=1)[0]
        result_mlu = mlu_custom_ext.ops.min_reduction_mlu(x_mlu)
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_69_conv_transpose2d_mlu(self):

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
        result_mlu = mlu_custom_ext.ops.conv_transpose2d_mlu(
        x_mlu,
        weight_mlu,
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

    def test_78_conv_transpose2d_mlu(self):

        batch_size = 16
        in_channels = 32
        out_channels = 64
        kernel_size = (3, 5)
        height = 128
        width = 256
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
        result_mlu = mlu_custom_ext.ops.conv_transpose2d_mlu(
        x_mlu,
        weight_mlu
        )
        np.testing.assert_array_almost_equal(result_mlu.cpu(), result_cpu, decimal=3)

if __name__ == "__main__":
    unittest.main()
