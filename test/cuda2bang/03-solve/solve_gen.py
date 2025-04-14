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
    output = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    state_c = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)

    gemvw_0 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    gemvw_1 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    gemvw_2 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    gemvw_3 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)

    gemvu_0 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    gemvu_1 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    gemvu_2 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    gemvu_3 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)

    bias_0 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    bias_1 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    bias_2 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)
    bias_3 = np.random.uniform(0, 1.0, size=(num,)).astype(np.float32)

    # concatenate this 14 arrays to input 
    input_array = np.concatenate((output, state_c, gemvw_0, gemvw_1, gemvw_2, gemvw_3, gemvu_0, gemvu_1, gemvu_2, gemvu_3, bias_0, bias_1, bias_2, bias_3), axis=0)

    input_gate_x = gemvw_0 + gemvu_0 + bias_0
    input_gate_y = gemvw_1 + gemvu_1 + bias_1
    forget_gate = gemvw_2 + gemvu_2 + bias_2
    output_gate = gemvw_3 + gemvu_3 + bias_3

    # compute sigmoid(input_gate_x)
    input_gate_x = 1.0 / (1.0 + np.exp(-input_gate_x))
    input_gate_y = np.tanh(input_gate_y)
    output_gate = 1.0 / (1.0 + np.exp(-output_gate))
    forget_gate = forget_gate + 1.0
    forget_gate = 1.0 / (1.0 + np.exp(-forget_gate))
    forget_gate = forget_gate * state_c
    state_c = input_gate_x * input_gate_y + forget_gate
    output = np.tanh(state_c) * output_gate

    # concatenate state_c and output to output
    output_array = np.concatenate((output, state_c), axis=0)

    dump_data(input_array,
              "input" + ".bin",
              fmt="binary",
              data_type="float32")

    dump_data(output_array,
              "expect" + ".bin",
              fmt="binary",
              data_type="float32")

if __name__ == "__main__":
    hidden_size = 256
    calc_expect_func(hidden_size)
