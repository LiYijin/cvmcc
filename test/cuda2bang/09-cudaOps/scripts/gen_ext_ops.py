import os

def merge_same_named_files(folder1, folder2, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    files1 = set(os.listdir(folder1))
    files2 = set(os.listdir(folder2))

    common_files = files1 & files2

    for filename in common_files:
        file1_path = os.path.join(folder1, filename)
        file2_path = os.path.join(folder2, filename)
        output_path = os.path.join(output_folder, filename)

        with open(file1_path, 'r', encoding='utf-8') as f1, \
             open(file2_path, 'r', encoding='utf-8') as f2:
            content1 = f1.read()
            content2 = f2.read()

        merged_content = content1 + content2

        with open(output_path, 'w', encoding='utf-8') as out:
            out.write(merged_content)

        print(f"Merged: {filename}")


folder1 = '../gen_bang_ops'
folder2 = '../mlu_custom_ext/gen_entry_codes'
output_folder = '../mlu_custom_ext/src/mlu'

merge_same_named_files(folder1, folder2, output_folder)
