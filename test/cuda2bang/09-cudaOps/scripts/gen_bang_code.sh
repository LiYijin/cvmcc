PROJECT_ROOT_DIR=../../../..
POLYGEIST_BUILD_DIR=$PROJECT_ROOT_DIR/build
LLVM_BUILD_DIR=$PROJECT_ROOT_DIR/mlir-build
CGEIST=$POLYGEIST_BUILD_DIR/bin/cgeist
CUDA_GPU_ARCH=sm_70

CU_SRC_DIR=${1:-"../cuda_ops"}  
BANG_DIR=${2:-"../gen_bang_ops"} 

export POLYGEIST_GPU_KERNEL_COARSEN_THREADS=1
export POLYGEIST_GPU_KERNEL_COARSEN_BLOCKS=1
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=32
export POLYGEIST_VECTORIZE_SIZE=1

# DEBUG_DIALECAT_CONVERSION=-debug-only=dialect-conversion
DEBUG_DIALECAT_CONVERSION=

mkdir -p $BANG_DIR

total_files=$(find "$CU_SRC_DIR" -name '*.cu' | wc -l)  
current_file=0  
failed_count=0
failed_files=()

for cu_file in "$CU_SRC_DIR"/*.cu; do  
    ((current_file++))  

    filename=$(basename -- "$cu_file")  
    filename_noext="${filename%.cu}"  

    # FIXME
    case "$filename_noext" in  
        level_1_prlblem_3_sample_0_Batched_matrix_multiplication | level_1_prlblem_10_sample_0_3D_tensor_matrix_multiplication | level_1_prlblem_29_sample_0_Softplus | level_1_prlblem_32_sample_0_HardTanh | level_1_prlblem_43_sample_0_Max_Pooling_3D | level_1_prlblem_45_sample_0_Average_Pooling_2D | level_1_prlblem_49_sample_0_Max_reduction_over_a_dimension | level_1_prlblem_53_sample_0_Min_reduction_over_a_dimension | level_1_prlblem_54_sample_0_conv_standard_3D__square_input__square_kernel | level_1_prlblem_66_sample_0_conv_standard_3D__asymmetric_input__asymmetric_kernel | level_1_prlblem_69_sample_0_conv_transposed_2D__asymmetric_input__asymmetric_kernel)  
            continue  
            ;;  
        *)  
            echo "[Generating Bang Code] $filename_noext ($current_file / $total_files)"  
            ;;  
    esac
    
    if $CGEIST --function=* -cuda-lower -output-intermediate-gpu -scal-rep=0 \
        -raise-scf-to-affine --cuda-gpu-arch=$CUDA_GPU_ARCH -parallel-licm=1 \
        -gpu-kernel-structure-mode=block_thread_noops --enable-buffer-elim=0 -O2 \
        -I$LLVM_BUILD_DIR/projects/openmp/runtime/src/ -resource-dir=$LLVM_BUILD_DIR/lib/clang/18/ \
        -I$LLVM_BUILD_DIR/projects/openmp/runtime/src/ -I/usr/local/cuda/include/ \
        -use-original-gpu-block-size --emit-npu=distribute.mincut -use-my-pass \
        $DEBUG_DIALECAT_CONVERSION -bang-dump-file=$BANG_DIR/$filename_noext.mlu "$cu_file" \
        -o "$filename_noext.o" > "$BANG_DIR/$filename_noext-output.txt" 2>&1; then
        echo "Done"
    else
        echo "Fail"
        ((failed_count++))
        failed_files+=("$filename_noext")
        if [ -e "$BANG_DIR/$filename_noext.mlu" ]; then  
            rm "$BANG_DIR/$filename_noext.mlu"
        fi
    fi

done  

echo
echo "------------ All files processed ------------" 
echo

echo "Generating BANG ops into: $BANG_DIR"

if [ ${#failed_files[@]} -gt 0 ]; then  
    echo "$failed_count / $total_files files failed to process, please check:"  
    for failed_file in "${failed_files[@]}"; do  
        echo "$failed_file"
    done 
    # exit 1
fi 
