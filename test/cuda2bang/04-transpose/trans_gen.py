import numpy as np

def dump_data(data, filename, fmt):
    if fmt in ["binary", "bin"]:
        with open(filename, "wb") as f_output:
            data.tofile(f_output)
    else:
        np.savetxt(filename, data, delimiter='\t', newline='\n')

def calc_expect_func(num):
    input1 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32).reshape(128, 128)

    output = np.ascontiguousarray(np.transpose(input1))

    dump_data(input1, "input0.bin", fmt="binary")

    dump_data(output, "expect.bin", fmt="binary")

if __name__ == "__main__":
    num = 128 * 128
    calc_expect_func(num)
