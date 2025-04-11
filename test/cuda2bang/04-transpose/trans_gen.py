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
    input1 = np.tile(np.arange(128), (128, 1)).astype(np.float32)#np.random.uniform(0, 1.0, size=(num,)).astype(np.float32).reshape(128, 128)
    # output = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    # 这里很奇怪，方阵的转置不会改变真正的存储，所以需要显示的存储
    # 这样才能dump的时候变成列优先的存储
    output = np.ascontiguousarray(np.transpose(input1))

    dump_data(input1,
              "input0" + ".bin",
              fmt="binary",
              data_type="float32")

    dump_data(output,
              "expect" + ".bin",
              fmt="binary",
              data_type="float32")

if __name__ == "__main__":
    num = 128 * 128
    calc_expect_func(num)
