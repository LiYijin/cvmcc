import os
import sys
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

base_dir = Path(os.path.dirname(__file__)).parent
gen_script = base_dir.parent / 'gen_bang_code.sh'
cuda_ops_dir = base_dir / 'cuda_ops'
bang_ops_dir = base_dir / 'gen_bang_ops'
entry_codes_dir = base_dir / 'gen_entry_codes'
src_dir = base_dir / 'mlu_custom_ext' / 'src' / 'mlu'
os.makedirs(bang_ops_dir, exist_ok=True)

cuda_ops = list(cuda_ops_dir.glob('*.cu'))
total_ops = len(cuda_ops)
failed_ops = []

# vectorize_width and block_size
configs = {
    'level_1_prlblem_2_sample_0_Standard_matrix_multiplication_': (16, 256),
    'level_1_prlblem_5_sample_0_Matrix_scalar_multiplication': (256, 256),
    'level_1_prlblem_6_sample_0_Matmul_with_large_K_dimension_': (16, 256),
    'level_1_prlblem_7_sample_0_Matmul_with_small_K_dimension_': (16, 256),
    'level_1_prlblem_8_sample_0_Matmul_with_irregular_shapes_': (32, 1024),
    'level_1_prlblem_11_sample_0_4D_tensor_matrix_multiplication': (1, 256),
    'level_1_prlblem_13_sample_0_Matmul_for_symmetric_matrices': (32, 1024),
    'level_1_prlblem_16_sample_0_Matmul_with_transposed_A': (16, 256),
    'level_1_prlblem_17_sample_0_Matmul_with_transposed_B': (16, 256),
    'level_1_prlblem_18_sample_0_Matmul_with_transposed_both': (16, 256),
    'level_1_prlblem_19_sample_0_ReLU': (1, 256),
    'level_1_prlblem_20_sample_0_LeakyReLU': (1, 256),
    'level_1_prlblem_22_sample_0_Tanh': (256, 256),
    'level_1_prlblem_27_sample_0_SELU_': (1, 256),
    'level_1_prlblem_29_sample_0_Softplus': (1, 256),
    'level_1_prlblem_47_sample_0_Sum_reduction_over_a_dimension': (1, 256),
    'level_1_prlblem_50_sample_0_Product_reduction_over_a_dimension': (1, 256),
    'level_1_prlblem_89_sample_0_cumsum': (1, 256),
    'level_1_prlblem_90_sample_0_cumprod': (1, 256),
    'level_1_prlblem_91_sample_0_cumsum_reverse': (1, 1),
    'level_1_prlblem_94_sample_0_MSELoss': (256, 256),
}

def generate_op(cu_file):
    basename = cu_file.stem
    kernel_file = bang_ops_dir / f"{basename}.mlu"
    entry_file = entry_codes_dir / f"{basename}.mlu"
    src_file = src_dir / f"{basename}.mlu"

    print(f"Generating {basename}...")
    vectorize_width, block_size = configs.get(basename, (1, 32))
    env = os.environ.copy()
    env['POLYGEIST_VECTORIZE_SIZE'] = str(vectorize_width)
    env['POLYGEIST_GPU_KERNEL_BLOCK_SIZE'] = str(block_size)
    cmd = [
        str(gen_script),
        str(cu_file),
        '-o',
        str(kernel_file),
    ]

    if subprocess.call(cmd, env=env) == 0:
        # TODO: remove entry files
        if entry_file.exists():
            with open(kernel_file, 'r', encoding='utf-8') as f1, \
                open(entry_file, 'r', encoding='utf-8') as f2:
                content1 = f1.read()
                content2 = f2.read()
            merged_content = content1 + content2
            with open(src_file, 'w', encoding='utf-8') as out:
                out.write(merged_content)
    else:
        print("Fail to generate: ", basename)
        failed_ops.append(basename)

with ProcessPoolExecutor() as executor:
    executor.map(generate_op, cuda_ops)

if failed_ops:
    print(f"{len(failed_ops)}/{total_ops} ops failed to generate:")
    for op in failed_ops:
        print(f"  {op}")
    sys.exit(1)
