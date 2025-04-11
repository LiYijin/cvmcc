import sys
import numpy as np


def dump_data(input_data, name, fmt, data_type):
    if fmt == "binary" or fmt == "bin":
        f_output = open(name, "wb")
        if (data_type == "float16"):
            for elem in np.nditer(input_data, op_flags=["readonly"]):
                f_output.write(np.float16(elem).tobytes())
        elif (data_type == "float32"):
            for elem in np.nditer(input_data, op_flags=["readonly"]):
                f_output.write(np.float32(elem).tobytes())
        elif (data_type == "int32"):
            for elem in np.nditer(input_data, op_flags=["readonly"]):
                f_output.write(np.int32(elem).tobytes())
        elif (data_type == "int8"):
            for elem in np.nditer(input_data, op_flags=["readonly"]):
                f_output.write(np.int8(elem).tobytes())
        elif (data_type == "uint8"):
            for elem in np.nditer(input_data, op_flags=["readonly"]):
                f_output.write(np.uint8(elem).tobytes())
    else:
        f_output = open(name, "w")
        index = 0
        for elem in np.nditer(input_data):
            f_output.write("%f\t" % elem)
            index += 1
            if index % 512 == 0:
                f_output.write("\n")

def calc_expect_func(rows, cols):
    vector = np.random.uniform(0, 1.0, size=(rows,)).astype(np.float32)
    matrix = np.random.uniform(0, 1.0, size=(rows, cols)).astype(np.float32)
    
    # vector = np.arange(1, rows+1, 1).astype(np.float32)
    # shape = (rows, cols)
    # matrix = np.arange(np.prod(shape)).reshape(shape).astype(np.float32)

    # Note: Here we use np.dot to calculate the vector * matrix, the cuda 
    # kernel will do the same thing
    output = np.dot(vector, matrix)

    # print first 10 elements:
    print(vector[:10])
    print(matrix[:10])
    print(output[:10])
    
    dump_data(vector,
              "input_0_vector" + ".bin",
              fmt="binary",
              data_type="float32")
    dump_data(matrix,
              "input_1_matrix" + ".bin",
              fmt="binary",
              data_type="float32")

    dump_data(output,
              "expect" + ".bin",
              fmt="binary",
              data_type="float32")

if __name__ == "__main__":
    rows = 256
    cols = 256
    calc_expect_func(rows, cols)
