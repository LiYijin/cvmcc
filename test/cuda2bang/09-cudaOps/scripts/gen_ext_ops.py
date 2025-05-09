import os
import sys
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

base_dir = Path(os.path.dirname(__file__)).parent
gen_script = base_dir.parent / 'gen_bang_code.sh'
cuda_ops_dir = base_dir / 'cuda_ops'
bang_ops_dir = base_dir / 'mlu_custom_ext' / 'src' / 'mlu'

cuda_ops = list(cuda_ops_dir.glob('*.cu'))
total_ops = len(cuda_ops)

# vectorize_width and block_size
configs = {
    'level_1_prlblem_1_sample_0_Square_matrix_multiplication_': (32, 1024),
    'level_1_prlblem_2_sample_0_Standard_matrix_multiplication_': (16, 256),
    'level_1_prlblem_4_sample_0_Matrix_vector_multiplication_': (1, 256),
    'level_1_prlblem_5_sample_0_Matrix_scalar_multiplication': (256, 256),
    'level_1_prlblem_6_sample_0_Matmul_with_large_K_dimension_': (16, 256),
    'level_1_prlblem_7_sample_0_Matmul_with_small_K_dimension_': (16, 256),
    'level_1_prlblem_8_sample_0_Matmul_with_irregular_shapes_': (32, 1024),
    'level_1_prlblem_9_sample_0_Tall_skinny_matrix_multiplication_': (16, 256),
    'level_1_prlblem_11_sample_0_4D_tensor_matrix_multiplication': (1, 256),
    'level_1_prlblem_13_sample_0_Matmul_for_symmetric_matrices': (32, 1024),
    'level_1_prlblem_16_sample_0_Matmul_with_transposed_A': (16, 256),
    'level_1_prlblem_17_sample_0_Matmul_with_transposed_B': (16, 256),
    'level_1_prlblem_18_sample_0_Matmul_with_transposed_both': (16, 256),
    'level_1_prlblem_19_sample_0_ReLU': (1, 256),
    'level_1_prlblem_20_sample_0_LeakyReLU': (1, 256),
    'level_1_prlblem_22_sample_0_Tanh': (256, 256),
    'level_1_prlblem_23_sample_0_Softmax': (1, 512),
    'level_1_prlblem_26_sample_0_GELU_': (256, 256),
    'level_1_prlblem_27_sample_0_SELU_': (1, 256),
    'level_1_prlblem_28_sample_0_HardSigmoid': (1, 256),
    'level_1_prlblem_29_sample_0_Softplus': (1, 256),
    'level_1_prlblem_31_sample_0_ELU': (1, 1024),
    'level_1_prlblem_33_sample_0_BatchNorm': (1, 256),
    'level_1_prlblem_39_sample_0_L2Norm_': (1, 256),
    'level_1_prlblem_40_sample_0_LayerNorm': (1, 256),
    'level_1_prlblem_41_sample_0_Max_Pooling_1D': (1, 1024),
    'level_1_prlblem_42_sample_0_Max_Pooling_2D': (1, 256),
    'level_1_prlblem_45_sample_0_Average_Pooling_2D': (1, 1024),
    'level_1_prlblem_47_sample_0_Sum_reduction_over_a_dimension': (1, 256),
    'level_1_prlblem_50_sample_0_Product_reduction_over_a_dimension': (1, 256),
    'level_1_prlblem_53_sample_0_Min_reduction_over_a_dimension': (1, 256),
    'level_1_prlblem_88_sample_0_MinGPTNewGelu': (256, 256),
    'level_1_prlblem_89_sample_0_cumsum': (1, 256),
    'level_1_prlblem_90_sample_0_cumprod': (1, 256),
    'level_1_prlblem_91_sample_0_cumsum_reverse': (1, 1),
    'level_1_prlblem_93_sample_0_masked_cumsum': (1, 256),
    'level_1_prlblem_94_sample_0_MSELoss': (256, 256),
    'level_1_prlblem_95_sample_0_CrossEntropyLoss': (1, 128),
    'level_1_prlblem_97_sample_0_CosineSimilarityLoss': (1, 256),
    'level_1_prlblem_99_sample_0_TripletMarginLoss': (1, 256),
    'level_1_prlblem_95_sample_0_CrossEntropyLoss': (1, 256),
    'level_1_prlblem_98_sample_0_KLDivLoss': (1, 256),
}

def generate_op(cu_file):
    basename = cu_file.stem
    # if not basename in configs:
    #     return 2    # skip unconfigured ops

    print(f"Generating {basename}...")
    bang_file = bang_ops_dir / f"{basename}.mlu"
    if basename in configs:
        vectorize_width, block_size = configs[basename]
    else:
        vectorize_width = 1
        block_size = 256
    env = os.environ.copy()
    env['POLYGEIST_VECTORIZE_SIZE'] = str(vectorize_width)
    env['POLYGEIST_GPU_KERNEL_BLOCK_SIZE'] = str(block_size)
    cmd = [
        str(gen_script),
        str(cu_file),
        '-o',
        str(bang_file),
    ]

    if subprocess.call(cmd, env=env) == 0:
        return 0
    else:
        print("Fail to generate: ", basename)
        return 1

success_ops = 0
failed_ops = 0
with ProcessPoolExecutor() as executor:
    for ret in executor.map(generate_op, cuda_ops):
        if ret == 0:
            success_ops += 1
        elif ret == 1:
            failed_ops += 1

print(f"{success_ops}/{total_ops} ops generated in {bang_ops_dir}")
if failed_ops > 0:
    print(f"{failed_ops}/{total_ops} ops failed to generate!")
    sys.exit(1)
