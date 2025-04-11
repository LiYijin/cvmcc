ROOT = $(CURDIR)
MLU_DIR=$(ROOT)
BIN_DIR=$(ROOT)/bin
OBJ_DIR=$(ROOT)/obj
SRC_DIR=$(ROOT)/
INC_DIR=$(ROOT)/
LIB_DIR=$(ROOT)/
MLU_FILE = $(wildcard $(MLU_DIR)/*.mlu)
CXX_FILE = $(wildcard $(SRC_DIR)/*.cpp)
LD_LIBS=gtest gtest_main absl_base pthread

MLU_OBJ = $(MLU_FILE:$(MLU_DIR)/%.mlu=$(OBJ_DIR)/%.o)
CXX_OBJ= $(CXX_FILE:$(SRC_DIR)/%.cpp=$(OBJ_DIR)/%.o)
EXE = run

MLU_CC = $(NEUWARE_HOME)/bin/cncc
CC = g++
LINKER = $(NEUWARE_HOME)/bin/cncc

CNCC_HOME = /usr/local/neuware

MLU_FLAG = -I$(INC_DIR) -std=c++17 -fPIC  --bang-mlu-arch=mtp_372 -DCNCC -pthread -O2 -include $(INC_DIR)/lstm_kernel.h
CXX_FLAG = -I$(INC_DIR) -I$(CNCC_HOME)/include -I/root/env/abseil-cpp -std=c++17 -fPIC -pthread -O2 
LINK_FLAG = $(CXX_FLAG) -rdynamic -L$(CNCC_HOME)/lib -L$(CNCC_HOME)/lib64 -lstdc++ -lcnnl -lpthread -lm -lcnrt -lcndrv -lcndev -lgtest -lgtest_main -labsl_base 


all: $(OBJ_DIR) $(BIN_DIR) $(BIN_DIR)/$(EXE) 

$(BIN_DIR)/$(EXE): $(MLU_OBJ) $(CXX_OBJ)
	$(LINKER) $^ -o $@ $(LINK_FLAG)

$(MLU_OBJ): $(OBJ_DIR)/%.o: $(MLU_DIR)/%.mlu
	$(MLU_CC) -c $< -o $@ $(MLU_FLAG)

$(CXX_OBJ): $(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(CC) -c $< -o $@ $(CXX_FLAG)

$(OBJ_DIR) $(BIN_DIR):
	mkdir -p $@

clean:
	rm -r $(OBJ_DIR) $(BIN_DIR)

run: $(BIN_DIR)/$(EXE)
	$(BIN_DIR)/$(EXE)

.PHONY: all clean run
