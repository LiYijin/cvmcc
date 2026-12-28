"""Run against the installed InfiniOps build on the current MLU."""

from statistics import median

import torch
import torch_mlu  # noqa: F401
import infini.ops


def time_us(fn):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(7):
        start, end = [torch.mlu.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 20)
    return median(samples)


torch.manual_seed(42)
stream = torch.mlu.current_stream().mlu_stream
print("dtype shape infini_us torch_sum_us torch_fp32_us")
for dtype in (torch.float16, torch.bfloat16, torch.float32):
    for shape in [(8, 2, 512), (128, 4, 4096), (1024, 8, 4096)]:
        x = torch.randn(shape, dtype=dtype, device="mlu")
        y = torch.empty((shape[0], shape[2]), dtype=dtype, device="mlu")
        ref = torch.empty_like(y)

        def run():
            infini.ops.moe_sum(x, y, stream=stream)

        run()
        torch.testing.assert_close(
            y, x.cpu().float().sum(1).to(dtype).mlu(), atol=1e-6, rtol=1e-5
        )
        print(
            dtype,
            shape,
            time_us(run),
            time_us(lambda: torch.sum(x, 1, out=ref)),
            time_us(lambda: x.float().sum(1).to(dtype)),
            flush=True,
        )
