import numpy as np

def dump_data(data, filename, fmt):
    if fmt in ["binary", "bin"]:
        with open(filename, "wb") as f_output:
            data.tofile(f_output)
    else:
        np.savetxt(filename, data, delimiter='\t', newline='\n')

def generate_data(rows, cols):
    vector = np.random.uniform(size=(rows,)).astype(np.float32)
    matrix = np.random.uniform(size=(rows, cols)).astype(np.float32)

    # Note: Here we use np.dot to calculate the vector * matrix, the cuda 
    # kernel will do the same thing
    output = np.dot(vector, matrix)

    # Transpose weight to fit MLU WRAM alignment
    wram_align = 16
    matrix = matrix.T.reshape((rows // wram_align // 4, wram_align, 4, cols))
    matrix = matrix.transpose((1, 0, 2, 3)).reshape((rows, cols))

    dump_data(vector, "input_0_vector.bin", fmt="binary")
    dump_data(matrix, "input_1_matrix.bin", fmt="binary")
    dump_data(output, "expect.bin", fmt="binary")

if __name__ == "__main__":
    rows = 256
    cols = 256
    generate_data(rows, cols)
