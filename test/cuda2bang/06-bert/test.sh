#!/bin/bash
set -e

# generate bang kernels and build
export POLYGEIST_VECTORIZE_SIZE=8
# export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=384
# ./convert_and_build.sh kernels/activate.cu
# echo "----------- 1/8: compile activate OK-----------"

export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=768
./convert_and_build.sh kernels/add_bias.cu
echo "----------- 2/8: compile add_bias OK-----------"

export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=384
./convert_and_build.sh kernels/add_bias_large.cu
echo "----------- 3/8: compile add_bias_large OK-----------"

export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=768
./convert_and_build.sh kernels/add_input.cu
echo "----------- 4/8: compile add_input OK-----------"

export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=128
./convert_and_build.sh kernels/reshape_384768_1238464.cu
echo "----------- 5/8: compile reshape_384768_1238464 OK-----------"

export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=32
./convert_and_build.sh kernels/softmax.cu
echo "----------- 6/8: compile softmax OK-----------"

export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=128
./convert_and_build.sh kernels/transpose.cu
echo "----------- 7/8: compile transpose OK-----------"

export POLYGEIST_VECTORIZE_SIZE=1
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=768
./convert_and_build.sh kernels/layernorm.cu
echo "----------- 8/8: compile layernorm OK-----------"

# build bert and link with generated kernels
cd src

# build baseline kernels
cncc --bang-mlu-arch=mtp_372 -O3 -std=c++14 -fPIC -c baseline.mlu -o baseline.o

# TODO: add softmax and layernorm, remove baseline
OBJS=(
    # ../kernels/activate.o
    ../kernels/add_bias.o
    ../kernels/add_bias_large.o
    ../kernels/add_input.o
    # ../kernels/layernorm.o
    ../kernels/reshape_384768_1238464.o
    # ../kernels/softmax.o
    ../kernels/transpose.o
    baseline.o
)

g++ -z muldefs -O3 -std=c++14 -I${NEUWARE_HOME}/include -L${NEUWARE_HOME}/lib64 bert.cpp -lcnrt -lcnnl -o bert "${OBJS[@]}"

echo "----------- running bert -----------"
./bert