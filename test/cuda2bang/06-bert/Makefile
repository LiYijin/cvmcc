ROOT = $(CURDIR)
CU_DIR=$(ROOT)/kernels
MLU_DIR=$(ROOT)/kernels
BIN_DIR=$(ROOT)/bin
OBJ_DIR=$(ROOT)/obj
SRC_DIR=$(ROOT)/src
INC_DIR=$(ROOT)
CU_FILE = $(wildcard $(CU_DIR)/*.cu)
CXX_FILE = $(wildcard $(SRC_DIR)/*.cpp)

MLU_FILE = $(CU_FILE:$(CU_DIR)/%.cu=$(MLU_DIR)/%.mlu)
MLU_OBJ = $(MLU_FILE:$(MLU_DIR)/%.mlu=$(OBJ_DIR)/%.o)
CXX_OBJ= $(CXX_FILE:$(SRC_DIR)/%.cpp=$(OBJ_DIR)/%.o)
EXE = bert

MLU_CC = $(NEUWARE_HOME)/bin/cncc
CC = g++
LINKER = $(NEUWARE_HOME)/bin/cncc

MLU_FLAG = -I$(INC_DIR) --bang-mlu-arch=mtp_372 -std=c++17 -fPIC -O3
CXX_FLAG = -I$(INC_DIR) -I$(NEUWARE_HOME)/include -std=c++17 -fPIC -O3
LINK_FLAG = -L$(NEUWARE_HOME)/lib64 -lstdc++ -lm -lcnrt -lcnnl

VECTORIZE_SIZE_activate=384
VECTORIZE_SIZE_add_bias=768
VECTORIZE_SIZE_add_bias_large=384
VECTORIZE_SIZE_add_input=768
VECTORIZE_SIZE_layernorm=768
VECTORIZE_SIZE_reshape_384768_1238464=32
VECTORIZE_SIZE_softmax=32
VECTORIZE_SIZE_transpose=32

BLOCK_SIZE_activate=384
BLOCK_SIZE_add_bias=768
BLOCK_SIZE_add_bias_large=384
BLOCK_SIZE_add_input=768
BLOCK_SIZE_layernorm=768
BLOCK_SIZE_reshape_384768_1238464=128
BLOCK_SIZE_softmax=32
BLOCK_SIZE_transpose=128

all: $(OBJ_DIR) $(BIN_DIR) $(MLU_DIR) $(BIN_DIR)/$(EXE)

$(BIN_DIR)/$(EXE): $(MLU_OBJ) $(CXX_OBJ)
	$(LINKER) $^ -o $@ $(LINK_FLAG)

$(MLU_OBJ): $(OBJ_DIR)/%.o: $(MLU_DIR)/%.mlu
	$(MLU_CC) -c $< -o $@ $(MLU_FLAG)

$(CXX_OBJ): $(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(CC) -c $< -o $@ $(CXX_FLAG)

$(MLU_FILE): $(MLU_DIR)/%.mlu: $(CU_DIR)/%.cu
	POLYGEIST_VECTORIZE_SIZE=$(VECTORIZE_SIZE_$*) \
	POLYGEIST_GPU_KERNEL_BLOCK_SIZE=$(BLOCK_SIZE_$*) \
		../gen_bang_code.sh $<

$(OBJ_DIR) $(BIN_DIR) $(MLU_DIR):
	mkdir -p $@

clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR)
	rm -f $(MLU_DIR)/*.mlu

run: $(OBJ_DIR) $(BIN_DIR) $(MLU_DIR) $(BIN_DIR)/$(EXE)
	$(BIN_DIR)/$(EXE)

.PHONY: all clean run
