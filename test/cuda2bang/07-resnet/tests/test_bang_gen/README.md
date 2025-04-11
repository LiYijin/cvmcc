# 测试说明

1. `bash ./gen_bang_code.sh`

测试将 CUDA Kernel 转换成 BANG Code 的功能。

执行此脚本后，将在 ./gen_results 目录下生成 ../cuda_ops 目录下的 CUDA Kernel 对应的 BANG Code。

> 目前可成功转换的 kernel：
> - add
> - batchNorm2d
> - paddingNaive
> - relu
> - softmax
> - split
> - transposeNaive
> 

2. `bash ./test_bang_code.sh`

测试 CUDA Kernel 转换成的 BANG Code 的正确性。

执行此脚本后，将自动运行正确性测试。

3. `bash ./test_resnet.sh`

测试用 CUDA Kernel 转换成的 BANG Code 替换手写算子后，resnet18 Network 的运行情况。脚本会优先选择自动生成的 .mlu 编译成的 .o 文件，无符合条件的 .o 时才选择链接手写算子。