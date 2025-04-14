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

def calc_expect_func(num):
    input1 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    input2 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)

    y = np.multiply(input1, input2)
    dump_data(input1,
              "input0" + ".bin",
              fmt="binary",
              data_type="float32")
    dump_data(input2,
              "input1" + ".bin",
              fmt="binary",
              data_type="float32")

    dump_data(y,
              "expect" + ".bin",
              fmt="binary",
              data_type="float32")

if __name__ == "__main__":
    num = 512
    calc_expect_func(num)
