#!/bin/bash

if [ $# -lt 1 ]; then
    echo "Usage: $0 <input_file>"
    echo "Environment variables:"
    echo "  POLYGEIST_VECTORIZE_SIZE: Vectorization width for kernel"
    echo "  POLYGEIST_GPU_KERNEL_BLOCK_SIZE: Block size for GPU kernel"
    exit 1
fi

INPUT=$1
OUTPUT="${INPUT%.*}.mlu"
DUMP_OUTPUT="${INPUT%.*}_${POLYGEIST_GPU_KERNEL_BLOCK_SIZE}.log"
shift

PROJECT_ROOT_DIR=../../..
POLYGEIST_BUILD_DIR=$PROJECT_ROOT_DIR/build
LLVM_BUILD_DIR=$PROJECT_ROOT_DIR/mlir-build
CGEIST=$POLYGEIST_BUILD_DIR/bin/cgeist
CUDA_GPU_ARCH=sm_70

export POLYGEIST_GPU_KERNEL_COARSEN_THREADS=1
export POLYGEIST_GPU_KERNEL_COARSEN_BLOCKS=1

$CGEIST $@ --function="*" -cuda-lower -output-intermediate-gpu -scal-rep=0 -raise-scf-to-affine -nocudalib --cuda-gpu-arch=$CUDA_GPU_ARCH -parallel-licm=1 -gpu-kernel-structure-mode=block_thread_noops --enable-buffer-elim=0 -O2 -resource-dir=$LLVM_BUILD_DIR/lib/clang/18 -use-original-gpu-block-size --emit-npu=distribute.mincut -use-my-pass -bang-dump-file=$OUTPUT $INPUT -o $INPUT.o > $DUMP_OUTPUT 2>&1
