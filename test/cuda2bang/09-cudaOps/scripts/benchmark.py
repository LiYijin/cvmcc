import torch
import numpy as np
import unittest
import time

import torch_mlu
import mlu_custom_ext


def time_mlu(fn, warmup=1, repeat=3):
    # warmup
    for _ in range(warmup):
        fn()
    torch.mlu.synchronize()

    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.mlu.synchronize()
    end = time.perf_counter()

    return (end - start) * 1000 / repeat  # ms


class BenchmarkTestCase(unittest.TestCase):
    warmup = 1
    repeat = 3

    def benchmark(self, name, fn):
        t = time_mlu(fn, self.warmup, self.repeat)
        print(f"[BENCH][MLU] {name:<30s}: {t:8.3f} ms")
        return t

class TestMLUBenchmark(BenchmarkTestCase):

    def test_1_matrix_multiply_mlu(self):
        N = 2048
        A_cpu = torch.randn(N, N)
        B_cpu = torch.randn(N, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        self.benchmark(
            "matrix_multiply_mlu",
            lambda: mlu_custom_ext.ops.matrix_multiply_mlu(A_mlu, B_mlu)
        )

    def test_2_matmul_2_mlu(self):
        M = 1024
        K = 4096
        N = 2048
        A_cpu = torch.randn(M, K)
        B_cpu = torch.randn(K, N)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        self.benchmark(
            "matmul_2_mlu",
            lambda: mlu_custom_ext.ops.matmul_2_mlu(A_mlu, B_mlu)
        )

    def test_3_batched_matmul_mlu(self):
        batch_size = 128
        m = 128
        k = 256
        n = 512
        A_cpu = torch.randn(batch_size, m, k)
        B_cpu = torch.randn(batch_size, k, n)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        self.benchmark(
            "batched_matmul_mlu",
            lambda: mlu_custom_ext.ops.batched_matmul_mlu(A_mlu, B_mlu)
        )

    def test_9_tall_skinny_matmul_mlu(self):
        M = 2048
        N = 16
        A_cpu = torch.randn(M, N)
        B_cpu = torch.randn(N, M)
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        self.benchmark(
            "tall_skinny_matmul_mlu",
            lambda: mlu_custom_ext.ops.tall_skinny_matmul_mlu(A_mlu, B_mlu)
        )
    
    def test_13_symmetric_matmul_mlu(self):
        N = 256
        A_cpu = torch.randn(N, N)
        A_cpu = (A_cpu + A_cpu.T) / 2  # Ensure symmetry
        B_cpu = torch.randn(N, N)
        B_cpu = (B_cpu + B_cpu.T) / 2  # Ensure symmetry
        A_mlu = A_cpu.to("mlu")
        B_mlu = B_cpu.to("mlu")
        self.benchmark(
            "symmetric_matmul_mlu",
            lambda: mlu_custom_ext.ops.symmetric_matmul_mlu(A_mlu, B_mlu)
        )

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
        self.benchmark(
            "max_pooling_2d_mlu",
            lambda: mlu_custom_ext.ops.max_pool2d_mlu(x_mlu, )
        )

    def test_95_cross_entropy_loss_mlu(self):
        batch_size = 4096
        num_classes = 10
        input_shape = (num_classes,)  # Output for each class
        
        predictions_cpu = torch.randn(batch_size, *input_shape)
        targets_cpu_long = torch.randint(0, num_classes, (batch_size,), dtype=torch.long)
        targets_cpu_int32 = targets_cpu_long.to(torch.int32)
        predictions_mlu = predictions_cpu.to("mlu")
        targets_mlu = targets_cpu_int32.to("mlu")
        self.benchmark(
            "cross_entropy_loss_mlu",
            lambda: mlu_custom_ext.ops.cross_entropy_mlu(predictions_mlu, targets_mlu)
        )


if __name__ == "__main__":
    unittest.main(verbosity=1)
