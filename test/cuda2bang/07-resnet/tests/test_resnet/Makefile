ROOT = $(CURDIR)
MLU_DIR = ../../kernels
SRC_DIR = ../../src
BIN_DIR = bin
HOST_OBJ_DIR = obj_host
DEV_OBJ_DIR = obj_dev

SRC_CPP = $(wildcard $(SRC_DIR)/*.cpp)
MLU_SRCS = $(wildcard $(MLU_DIR)/*.mlu)

CXX_OBJS = $(addprefix $(HOST_OBJ_DIR)/, $(notdir $(SRC_CPP:.cpp=.o))) $(HOST_OBJ_DIR)/test_resnet.o
MLU_OBJS = $(addprefix $(DEV_OBJ_DIR)/, $(notdir $(MLU_SRCS:.mlu=.o)))
ALL_OBJS = $(CXX_OBJS) $(MLU_OBJS)

EXE = $(BIN_DIR)/test_resnet

CXX = g++
MLU_CC = $(NEUWARE_HOME)/bin/cncc

INC_DIRS = -I$(SRC_DIR) -I$(MLU_DIR) -I$(NEUWARE_HOME)/include

CXX_FLAGS = -std=c++17 -fPIC -pthread -Og $(INC_DIRS)
MLU_FLAGS = -std=c++17 -fPIC --bang-mlu-arch=mtp_372 -pthread -Og $(INC_DIRS)

LDFLAGS = $(CXX_FLAG) -L$(NEUWARE_HOME)/lib64 -lstdc++ -lpthread -lcnnl -lcnrt

.PHONY: all clean run

all: $(BIN_DIR) $(HOST_OBJ_DIR) $(DEV_OBJ_DIR) $(EXE)

$(EXE): $(ALL_OBJS)
	$(CXX) $^ -o $@ $(LDFLAGS)

$(HOST_OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp | $(HOST_OBJ_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(HOST_OBJ_DIR)/%.o: $(ROOT)/%.cpp | $(HOST_OBJ_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(DEV_OBJ_DIR)/%.o: $(MLU_DIR)/%.mlu | $(DEV_OBJ_DIR)
	$(MLU_CC) $(MLU_FLAGS) -c $< -o $@

$(BIN_DIR) $(HOST_OBJ_DIR) $(DEV_OBJ_DIR):
	mkdir -p $@

clean:
	rm -rf $(HOST_OBJ_DIR) $(DEV_OBJ_DIR) $(BIN_DIR)

run: $(EXE)
	./$(EXE)