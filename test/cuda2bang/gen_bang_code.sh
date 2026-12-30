#!/bin/bash

usage() {
    echo "Usage: $0 [-o output] [-v] input"
    echo "Options:"
    echo "  -h          Show this help message"
    echo "  -v          Verbose mode"
    echo "  -o output   Specify the output file name"
    echo "Environment variables:"
    echo "  CUDA2BANG_VECTORIZE_REDUCTIONS=1: tile masked reductions (disjoint buffers)"
    echo "  CUDA2BANG_VECTORIZE_FLOAT=1: tile independent contiguous float loops (allows reassociation and reciprocal multiply)"
    echo "  CUDA2BANG_TILE_THREADS=1: stage independent guarded lanes in NRAM"
    echo "  CUDA2BANG_BOOL_SUFFIX=1: append boolean template arguments to kernel names"
    echo "  POLYGEIST_VECTORIZE_SIZE:           Vectorization width for kernel"
    echo "  POLYGEIST_GPU_KERNEL_BLOCK_SIZE:    Block size for GPU kernel"
}

TMP=$(getopt -o ho:v -- "$@")
if [ $? -ne 0 ]; then
    usage
    exit 1
fi
VERBOSE=0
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
        -v)
            VERBOSE=1
            shift
            ;;
        --)
            shift
            break
            ;;
        *)
            echo "Error: Invalid option $1"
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
if [ $VERBOSE -ne 1 ]; then
    DUMP_OUTPUT=/dev/null
else
    DUMP_OUTPUT=/dev/stdout
fi
shift

PROJECT_ROOT_DIR=$(dirname "$0")/../..
POLYGEIST_BUILD_DIR=$PROJECT_ROOT_DIR/build
LLVM_BUILD_DIR=$PROJECT_ROOT_DIR/mlir-build
CGEIST=$POLYGEIST_BUILD_DIR/bin/cgeist
CUDA_GPU_ARCH=${CUDA2BANG_CUDA_ARCH:-sm_70}
CUDA_PATH_ARG=()
if [ -n "${CUDA_PATH:-}" ]; then
    CUDA_PATH_ARG=(-cuda-path="$CUDA_PATH")
fi

export POLYGEIST_GPU_KERNEL_COARSEN_THREADS=1
export POLYGEIST_GPU_KERNEL_COARSEN_BLOCKS=1

$CGEIST --function="*" -cuda-lower -output-intermediate-gpu -scal-rep=0 -raise-scf-to-affine \
    -nocudalib --cuda-gpu-arch=$CUDA_GPU_ARCH "${CUDA_PATH_ARG[@]}" -parallel-licm=1 -gpu-kernel-structure-mode=block_thread_noops \
    --enable-buffer-elim=0 -O2 -resource-dir=$LLVM_BUILD_DIR/lib/clang/18 -use-original-gpu-block-size \
    --emit-npu=distribute.mincut -use-my-pass -bang-dump-file=$OUTPUT $INPUT -o $INPUT.o > $DUMP_OUTPUT 2>&1
