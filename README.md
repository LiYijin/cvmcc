# CUDA2Bang

CUDA2Bang is a compiler-based toolchain that translates CUDA programs into
BANG/MLU-compatible code for Cambricon NPUs. It is built on top of LLVM, MLIR,
and Polygeist, and focuses on converting CUDA SIMT semantics into vector-
and tensor-oriented execution suitable for NPU architectures.

The project  is intended for research and experimentation on CUDA-to-NPU compilation.

---

## Background

CUDA kernels follow the SIMT (Single Instruction, Multiple Thread) execution
model, relying on implicit warp-level execution and synchronization. In contrast,
Cambricon MLU devices expose explicit vector and tensor execution units via the
BANG programming model.

CUDA2Bang bridges this gap by:
- Making CUDA’s implicit parallelism explicit
- Representing grid, block, warp, and thread hierarchies as structured loop nests
- Applying vectorization and tiling to map SIMT execution onto NPU hardware

---

## Cloning the Repository

This project depends on multiple git submodules. Always clone the repository
recursively:

```bash
git clone --recursive <repository-url>
```

If you already cloned the repository without submodules:

```bash
git submodule update --init --recursive
```

---

## Build Environment

The CI pipeline and recommended local environment use the following Docker image:

```
cuda2bang:v2
```

Using the same image locally is strongly recommended.

### Start a Docker Container

```bash
docker run -it \
  --privileged \
  --pid=host \
  --net=host \
  -v /usr/bin/cnmon:/usr/bin/cnmon \
  cuda2bang:v2 \
  /bin/bash
```

---

## Build Instructions

### Build LLVM / MLIR

```bash
mkdir mlir-build
cd mlir-build

cmake -G Ninja \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS="mlir;clang" \
  -DCMAKE_CXX_FLAGS="-ltinfo" \
  -DBUILD_SHARED_LIBS=ON \
  ../llvm-project/llvm

ninja
cd ..
```

---

### Build Polygeist / CUDA2Bang

```bash
mkdir build
cd build

cmake -G Ninja \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DMLIR_DIR=../mlir-build/lib/cmake/mlir \
  -DCLANG_DIR=../mlir-build/lib/cmake/clang \
  ..

ninja
```

---

## Testing

All tests are located under `test/cuda2bang`.

### Operator-Level Tests

```bash
cd test/cuda2bang/01-vecadd && ./test.sh
cd ../02-gemv && ./test.sh
cd ../03-solve && ./test.sh
cd ../04-transpose && ./test.sh
cd ../05-vecmul && ./test.sh
```

---

### Model-Level Tests

#### BERT

```bash
cd test/cuda2bang/06-bert
make -j
make run
```

#### ResNet

```bash
cd test/cuda2bang/07-resnet
make -j
make run
```

#### LSTM

```bash
cd test/cuda2bang/08-lstm
make -j
make run
```

---

### CUDA Ops Tests

```bash
cd test/cuda2bang/09-cudaOps/scripts
python3 gen_ext_ops.py
pip3 install .. --no-build-isolation
python3 unittests.py
```

---

## CI Notes

- LLVM/MLIR and Polygeist are built once during the build stage
- ccache is enabled to reduce compilation time
- Build artifacts are reused across all test stages
- Git submodules are fetched recursively

---

## Notes on BANG

BANG is the kernel-level programming abstraction for Cambricon MLU devices,
analogous to CUDA for NVIDIA GPUs. CUDA2Bang focuses on translating CUDA SIMT
kernels into BANG-style vector and tensor execution suitable for NPU hardware.
