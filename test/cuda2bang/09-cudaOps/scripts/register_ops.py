import os
import re
from pathlib import Path
import argparse 


def get_func_body(content):
    stack = []  
    start_index = -1  
    end_index = -1  
    
    for index, char in enumerate(content):  
        if char == '{':  
            if not stack:
                start_index = index  
            stack.append(char)  
        elif char == '}':  
            if stack:  
                stack.pop()  
            if not stack:
                end_index = index  
                break  
                
    if start_index != -1 and end_index != -1:  
        return content[start_index + 1:end_index]  
    
    return None 


def split_parameters(param_list):   
    params = []  
    current_param = []  
    stack = []

    for char in param_list:  
        if char == '<':
            stack.append(char)  
        elif char == '>':
            if stack:  
                stack.pop()  
        elif char == ',' and not stack: 
            params.append(''.join(current_param).strip())
            current_param = []
            continue

        current_param.append(char) 

    if current_param:  
        params.append(''.join(current_param).strip())  

    return params  


def process_mlu_files(MLU_INPUT_DIR, kernels_header_file):
    kernel_pattern = re.compile(
        r'__mlu_global__\s+void\s+(\w+)\(([^)]*)\)\s*{',
        re.MULTILINE
    )

    for mlu_file in Path(MLU_INPUT_DIR).glob('*.mlu'):
        print(f"Processing {mlu_file.name}...")

        with open(mlu_file, 'r+', encoding='utf-8') as f:
            content = f.read()
            
            matches = kernel_pattern.findall(content)
            if not matches:
                print(f"No kernel found in {mlu_file}")
                continue
                
            header_decls = []
            
            for func_name, params in matches:
                if params == '':
                    params_ = "int elem_num"
                else:
                    params_ = params + ", int elem_num"

                entry_func = f"void {func_name}_entry({params_})"
                header_decls.append(f"{entry_func};")
            
        with open(kernels_header_file, 'a', encoding='utf-8') as hf:
            hf.write('\n'.join(header_decls))
            hf.write("\n")
            
        print(f"    Generated {header_decls}")


def process_fwd_codes(FWD_FINAL_DIR, MLU_INPUT_DIR, REG_DIR):
    for header_file in Path(FWD_FINAL_DIR).glob('*.h'):
        with open(header_file, 'r', encoding='utf-8') as f:
            content = f.read()

        func_match = re.search(
            r'torch::Tensor\s+(\w+)\(([^)]*)\)\;',
            content,
            re.MULTILINE
        )
        if not func_match:
            print(f"Func Decl Not Found: {header_file}")
            continue

        func_name = func_match.group(1)
        params = func_match.group(2)

        register_params = ''
        register_names = ''
        param_lines = split_parameters(params)

        for p in param_lines:
            last_space_index = p.rfind(' ')
            type = p[:last_space_index].strip()
            name = p[last_space_index + 1:].strip()
            if type == 'torch::Tensor':
                type = 'Tensor'
            register_params += (f"{name}:{type},")
            register_names += (f"{name},")

        print(f"Registering {func_name} ...")

        with open(f"{REG_DIR}/__init__.py", 'a', encoding='utf-8') as f:
            f.write(f"\nfrom .custom_ops import {func_name}")

        with open(f"{REG_DIR}/custom_ops.py", 'a', encoding='utf-8') as f:
            f.write(f"\n\ndef {func_name}({register_params}):")
            f.write(f"\n    return torch.ops.mlu_custom_ext.{func_name}({register_names})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--MLU_INPUT_DIR', type=str, default="../mlu_custom_ext/src/mlu", help='修改后 .mlu 文件存储目录')
    parser.add_argument('--FWD_FINAL_DIR', type=str, default="../mlu_custom_ext/src", help="torch_mlu forward code 生成目录")
    parser.add_argument('--REG_DIR', type=str, default="../mlu_custom_ext/ops", help="torch_mlu 算子注册目录")
    
    args = parser.parse_args() 
    print(f"MLU_INPUT_DIR: {args.MLU_INPUT_DIR}")  
    print(f"FWD_FINAL_DIR: {args.FWD_FINAL_DIR}") 
    print(f"REG_DIR: {args.REG_DIR}") 

    os.makedirs(args.MLU_INPUT_DIR, exist_ok=True)
    os.makedirs(args.FWD_FINAL_DIR, exist_ok=True)
    os.makedirs(args.REG_DIR, exist_ok=True)
     
    kernels_header_file = os.path.join(args.MLU_INPUT_DIR, 'gen_kernels.h') 
    with open(kernels_header_file, 'w') as f:  
        f.write("#pragma once\n")
        f.write("#include <cnrt.h>\n\n")
        f.write("// Auto-generated declarations\n")

    print("\nGenerating entry code headers for MLU Kernels...")
    if process_mlu_files(args.MLU_INPUT_DIR, kernels_header_file):
        print("\nDone")

    print("\nGenerating register code for Ops...")
    with open(f"{args.REG_DIR}/__init__.py", 'a', encoding='utf-8') as f:
        f.truncate(0)

    with open(f"{args.REG_DIR}/custom_ops.py", 'a', encoding='utf-8') as f:
        f.truncate(0)
        f.write(f"\nimport torch")
        f.write(f"\nfrom torch import Tensor\n")
    if process_fwd_codes(args.FWD_FINAL_DIR, args.MLU_INPUT_DIR, args.REG_DIR):
        print("\nDone")
    print("\nRegister completed!")