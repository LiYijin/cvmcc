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
    'level_1_prlblem_3_sample_0_Batched_matrix_multiplication': (1, 1),
    'level_1_prlblem_5_sample_0_Matrix_scalar_multiplication': (256, 256),
    'level_1_prlblem_6_sample_0_Matmul_with_large_K_dimension_': (16, 256),
    'level_1_prlblem_7_sample_0_Matmul_with_small_K_dimension_': (16, 256),
    'level_1_prlblem_8_sample_0_Matmul_with_irregular_shapes_': (32, 1024),
    'level_1_prlblem_9_sample_0_Tall_skinny_matrix_multiplication_': (16, 256),
    'level_1_prlblem_12_sample_0_Matmul_with_diagonal_matrices_': (1, 1),
    'level_1_prlblem_13_sample_0_Matmul_for_symmetric_matrices': (32, 1024),
    'level_1_prlblem_14_sample_0_Matmul_for_upper_triangular_matrices': (1, 1),
    'level_1_prlblem_15_sample_0_Matmul_for_lower_triangular_matrices': (1, 1),
    'level_1_prlblem_16_sample_0_Matmul_with_transposed_A': (16, 256),
    'level_1_prlblem_17_sample_0_Matmul_with_transposed_B': (16, 256),
    'level_1_prlblem_18_sample_0_Matmul_with_transposed_both': (16, 256),
    'level_1_prlblem_22_sample_0_Tanh': (256, 256),
    'level_1_prlblem_23_sample_0_Softmax': (1, 512),
    'level_1_prlblem_26_sample_0_GELU_': (256, 256),
    'level_1_prlblem_31_sample_0_ELU': (1, 1024),
    'level_1_prlblem_34_sample_0_InstanceNorm': (1, 32),
    'level_1_prlblem_35_sample_0_GroupNorm': (1, 32),
    'level_1_prlblem_40_sample_0_LayerNorm': (1, 32),
    'level_1_prlblem_46_sample_0_Average_Pooling_3D': (1, 1),
    'level_1_prlblem_51_sample_0_Argmax_over_a_dimension': (1, 1),
    'level_1_prlblem_52_sample_0_Argmin_over_a_dimension': (1, 1),
    'level_1_prlblem_54_sample_0_conv_standard_3D__square_input__square_kernel': (1, 1024),
    'level_1_prlblem_59_sample_0_conv_std_3d_asymm_inp_sq_kernel': (1, 1024),
    'level_1_prlblem_64_sample_0_conv_trans_1d_kernel': (1, 1),
    'level_1_prlblem_67_sample_0_conv_std_1d_kernel': (1, 1),
    'level_1_prlblem_69_sample_0_conv_transposed_2D__asymmetric_input__asymmetric_kernel': (1, 1),
    'level_1_prlblem_82_sample_0_conv_depthwise_2D_sq_inp_sq_kernel': (1, 1),
    'level_1_prlblem_83_sample_0_conv_depthwise_2d_sq_inp_asymm_kernel': (1, 1),
    'level_1_prlblem_84_sample_0_conv_depthwise_2D_asymm_inp_sq_kernel': (1, 1),
    'level_1_prlblem_85_sample_0_conv_depthwise_2D_asymm_inp_asymm_kernel': (1, 1),
    'level_1_prlblem_88_sample_0_MinGPTNewGelu': (256, 256),
    'level_1_prlblem_91_sample_0_cumsum_reverse': (1, 1),
    'level_1_prlblem_92_sample_0_cumsum_exclusive_kernel': (1, 1),
    'level_1_prlblem_94_sample_0_MSELoss': (256, 256),
    'level_1_prlblem_95_sample_0_CrossEntropyLoss': (1, 128),
}

cast_types = [
    'level_1_prlblem_41_sample_0_Max_Pooling_1D',
    'level_1_prlblem_42_sample_0_Max_Pooling_2D',
    'level_1_prlblem_43_sample_0_Max_Pooling_3D',
    'level_1_prlblem_44_sample_0_Average_Pooling_1D',
    'level_1_prlblem_45_sample_0_Average_Pooling_2D',
    'level_1_prlblem_46_sample_0_Average_Pooling_3D',
    'level_1_prlblem_51_sample_0_Argmax_over_a_dimension',
    'level_1_prlblem_52_sample_0_Argmin_over_a_dimension',
    'level_1_prlblem_55_sample_0_conv_std_2d_asymm_inp_sq',
    'level_1_prlblem_56_sample_0_conv_std_2d_asymm_inp_asymm',
    'level_1_prlblem_62_sample_0_conv_std_2d_sq_inp_asymm',
    'level_1_prlblem_63_sample_0_conv_std_2d_sq_inp_sq_kernel',
    'level_1_prlblem_65_sample_0_conv_transposed_2D_sq_inp_asymmetric_kernel',
    'level_1_prlblem_54_sample_0_conv_standard_3D__square_input__square_kernel',
    'level_1_prlblem_57_sample_0_conv_transposed_2D_sq_inp_sq_kernel',
    'level_1_prlblem_58_sample_0_conv_transposed_3D_asymmetric_inp_asymmetric_kernel',
    'level_1_prlblem_59_sample_0_conv_std_3d_asymm_inp_sq_kernel',
    'level_1_prlblem_60_sample_0_conv_std_3d_sq_inp_asymm_kernel',
    'level_1_prlblem_61_sample_0_conv_transposed_3d_sq_inp_sq_kernel',
    'level_1_prlblem_64_sample_0_conv_trans_1d_kernel',
    'level_1_prlblem_66_sample_0_conv_standard_3D__asymmetric_input__asymmetric_kernel',
    'level_1_prlblem_67_sample_0_conv_std_1d_kernel',
    'level_1_prlblem_68_sample_0_conv_transposed_3d_sq_inp_asymm_kernel',
    'level_1_prlblem_69_sample_0_conv_transposed_2D__asymmetric_input__asymmetric_kernel',
    'level_1_prlblem_70_sample_0_conv_transposed_3D_asymmetric_inp_sq_kernel',
    'level_1_prlblem_71_sample_0_conv_transposed_2D_asymmetric_inp_sq_kernel',
    'level_1_prlblem_72_sample_0_conv_transposed_3D_asymmetric_inp_asymmetric_spg_kernel',
    'level_1_prlblem_73_sample_0_conv_transposed_3d_asymm_inp_sq_spg_kernel',
    'level_1_prlblem_74_sample_0_conv_trans_1d_d_mlu',
    'level_1_prlblem_75_sample_0_conv_trans_2d_asymm_inp_asymm_sgpd_kernel',
    'level_1_prlblem_76_sample_0_conv_std_1d_ds_kernel',
    'level_1_prlblem_77_sample_0_conv_trans_3d_sq_inp_sq_pds_kernel',
    'level_1_prlblem_78_sample_0_conv_transposed_2D_asymmetric_input_asymmetric_kernel___padded__',
    'level_1_prlblem_79_sample_0_conv_trans_1d_asymm_inp_sq_psd_kernel',
    'level_1_prlblem_80_sample_0_conv_std_2d_sq_inp_asymm_dp_kernel',
    'level_1_prlblem_81_sample_0_conv_trans_2d_asymm_inp_sq_dps_kernel',
    'level_1_prlblem_82_sample_0_conv_depthwise_2D_sq_inp_sq_kernel',
    'level_1_prlblem_83_sample_0_conv_depthwise_2d_sq_inp_asymm_kernel',
    'level_1_prlblem_84_sample_0_conv_depthwise_2D_asymm_inp_sq_kernel',
    'level_1_prlblem_85_sample_0_conv_depthwise_2D_asymm_inp_asymm_kernel',
    'level_1_prlblem_86_sample_0_conv_depthwise_separable_2D_kernel',
    'level_1_prlblem_87_sample_0_conv_pointwise_2D_kernel',
]

def generate_op(cu_file):
    basename = cu_file.stem

    print(f"Generating {basename}...")
    bang_file = bang_ops_dir / f"{basename}.mlu"
    if basename in configs:
        vectorize_width, block_size = configs[basename]
    else:
        # default setting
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
        if basename in cast_types:
            with open(bang_file, 'r', encoding='utf-8') as file:
                content = file.read()
            new_content = content.replace('size_t', 'int32_t')
            with open(bang_file, 'w', encoding='utf-8') as file:
                file.write(new_content)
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
