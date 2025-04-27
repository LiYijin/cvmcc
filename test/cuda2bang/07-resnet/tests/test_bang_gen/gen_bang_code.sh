PROJECT_ROOT_DIR=../../../../..
POLYGEIST_BUILD_DIR=$PROJECT_ROOT_DIR/build
LLVM_BUILD_DIR=$PROJECT_ROOT_DIR/mlir-build
CGEIST=$POLYGEIST_BUILD_DIR/bin/cgeist
CUDA_GPU_ARCH=sm_70
CU_SRC_DIR=../../cuda_ops

export POLYGEIST_GPU_KERNEL_COARSEN_THREADS=1
export POLYGEIST_GPU_KERNEL_COARSEN_BLOCKS=1

# DEBUG_DIALECAT_CONVERSION=-debug-only=dialect-conversion
DEBUG_DIALECAT_CONVERSION=

for cu_file in "$CU_SRC_DIR"/*.cu; do
    filename=$(basename -- "$cu_file")
    filename_noext="${filename%.cu}"

    if [ "$filename_noext" == "batchnorm2d" ] || 
        [ "$filename_noext" == "paddingNaive" ]; then
        export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=32
        export POLYGEIST_VECTORIZE_SIZE=1
    elif [ "$filename_noext" == "transposeNaive" ]; then
        export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=512
        export POLYGEIST_VECTORIZE_SIZE=1
    else
        export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=8192
        export POLYGEIST_VECTORIZE_SIZE=512
    fi

    echo "[Generating] $filename_noext"

    if [ "$filename_noext" == "pooling" ]; then
      echo "Skip"
      continue
    fi

    $CGEIST --function=* -cuda-lower -output-intermediate-gpu -scal-rep=0 \
        -raise-scf-to-affine -nocudalib --cuda-gpu-arch=$CUDA_GPU_ARCH \
        -parallel-licm=1 -gpu-kernel-structure-mode=block_thread_noops \
        --enable-buffer-elim=0 -O2 -resource-dir=$LLVM_BUILD_DIR/lib/clang/18 \
        -use-original-gpu-block-size --emit-npu=distribute.mincut -use-my-pass \
        $DEBUG_DIALECAT_CONVERSION -bang-dump-file=./gen_results/$filename_noext.mlu "$cu_file" \
        -o "$filename_noext.o" > "./gen_results/$filename_noext-output.log" 2>&1 && echo "Done"

done
