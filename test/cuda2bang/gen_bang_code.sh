#!/bin/bash

usage() {
    echo "Usage: $0 [-o output] input"
    echo "Options:"
    echo "  -h          Show this help message"
    echo "  -o output   Specify the output file name"
    echo "Environment variables:"
    echo "  POLYGEIST_VECTORIZE_SIZE:           Vectorization width for kernel"
    echo "  POLYGEIST_GPU_KERNEL_BLOCK_SIZE:    Block size for GPU kernel"
}

TMP=$(getopt -o ho: -- "$@")
if [ $? -ne 0 ]; then
    usage
    exit 1
fi
eval set -- "$TMP"
while true; do
    case "$1" in
        -h)
            usage
            exit 0
            ;;
        -o)
            OUTPUT="$2"
            shift 2
            ;;
        --)
            shift
            break
            ;;
        *)
            echo "Error: Invalid option"
            usage
            exit 1
            ;;
    esac
done

if [ $# -ne 1 ]; then
    echo "Error: Missing input file"
    usage
    exit 1
fi
INPUT=$1
if [ -z "$OUTPUT" ]; then
    OUTPUT="${INPUT%.*}.mlu"
fi
DUMP_OUTPUT="${OUTPUT%.*}_${POLYGEIST_GPU_KERNEL_BLOCK_SIZE}.log"
shift

PROJECT_ROOT_DIR=$(dirname "$0")/../..
POLYGEIST_BUILD_DIR=$PROJECT_ROOT_DIR/build
LLVM_BUILD_DIR=$PROJECT_ROOT_DIR/mlir-build
CGEIST=$POLYGEIST_BUILD_DIR/bin/cgeist
CUDA_GPU_ARCH=sm_70

export POLYGEIST_GPU_KERNEL_COARSEN_THREADS=1
export POLYGEIST_GPU_KERNEL_COARSEN_BLOCKS=1

$CGEIST $@ --function="*" -cuda-lower -output-intermediate-gpu -scal-rep=0 -raise-scf-to-affine \
    -nocudalib --cuda-gpu-arch=$CUDA_GPU_ARCH -parallel-licm=1 -gpu-kernel-structure-mode=block_thread_noops \
    --enable-buffer-elim=0 -O2 -resource-dir=$LLVM_BUILD_DIR/lib/clang/18 -use-original-gpu-block-size \
    --emit-npu=distribute.mincut -use-my-pass -bang-dump-file=$OUTPUT $INPUT -o $INPUT.o > $DUMP_OUTPUT 2>&1
