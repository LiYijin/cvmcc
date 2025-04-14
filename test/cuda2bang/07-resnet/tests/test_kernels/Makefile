ROOT = $(CURDIR)
MLU_DIR = ../../kernels
SRC_DIR = $(CURDIR)
BIN_DIR = bin
OBJ_DIR = obj

TEST_SRC = $(ROOT)/test_kernels.cpp
SRC_CPP = $(wildcard $(SRC_DIR)/*.cpp)
MLU_SRCS = $(wildcard $(MLU_DIR)/*.mlu)

CXX_OBJS = $(addprefix $(OBJ_DIR)/, $(notdir $(SRC_CPP:.cpp=.o))) $(OBJ_DIR)/test_kernels.o
MLU_OBJS = $(addprefix $(OBJ_DIR)/, $(notdir $(MLU_SRCS:.mlu=.o)))
ALL_OBJS = $(CXX_OBJS) $(MLU_OBJS)

EXE = $(BIN_DIR)/test_kernels

CXX = g++
MLU_CC = $(NEUWARE_HOME)/bin/cncc

INC_DIRS = -I$(SRC_DIR) -I$(MLU_DIR) -I$(NEUWARE_HOME)/include

CXX_FLAGS = -std=c++17 -fPIC -pthread -O3 $(INC_DIRS)
MLU_FLAGS = -std=c++17 -fPIC --bang-mlu-arch=mtp_372 -DCNCC -pthread -O3 $(INC_DIRS)

LDFLAGS = $(CXX_FLAG) -L$(NEUWARE_HOME)/lib64 -lstdc++ -lpthread -lm -lcnrt -lgtest -lgtest_main

.PHONY: all clean run

all: $(BIN_DIR) $(OBJ_DIR) $(EXE)

$(EXE): $(ALL_OBJS)
	$(CXX) $^ -o $@ $(LDFLAGS)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp | $(OBJ_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: $(ROOT)/%.cpp | $(OBJ_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: $(MLU_DIR)/%.mlu | $(OBJ_DIR)
	$(MLU_CC) $(MLU_FLAGS) -c $< -o $@

$(BIN_DIR) $(OBJ_DIR):
	mkdir -p $@

clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR)

run: $(EXE)
	./$(EXE)