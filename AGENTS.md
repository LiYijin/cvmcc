# Repository Guidelines

## CUDA to BANG conversion for InfiniOps

Run commands from the cvmcc root. The examples assume an adjacent InfiniOps checkout. Build the configured compiler with `ninja -C build cgeist`. The converter `test/cuda2bang/gen_bang_code.sh` uses `build/bin/cgeist` and Clang resources under `mlir-build/lib/clang/18`. Its interface is `bash test/cuda2bang/gen_bang_code.sh [-v] -o output.mlu input.cu`. Use a temporary or build directory for the input because the driver can write an object beside it. Use `-v` to inspect conversion failures.

### Compiler maintenance

- `tools/cgeist/Lib/clang-mlir.cc` handles native half and bfloat16 types, avoids lowering invalid instantiations and preserves the CUDA kernel spelling in `polygeist.kernel_name`. Keep that attribute through `lib/polygeist/Passes/ConvertParallelToGPU.cpp`. The BANG emitter uses it before attempting demangling so CUDA template specializations retain their overload names.
- `lib/NPU/NPUToCppTranslation.cpp` emits floating-point casts, `__half` and `__bang_bfloat16` for scalar and memref types. Preserve translation failure propagation in `tools/cgeist/driver.cc` for file and stdout output.
- `ColumnReduction` recognizes masked FP32 row reductions by MLIR data flow. Keep matching independent of the kernel name. Reject column-dependent predicates and unsupported side effects. Preserve routing checks, slot order and FP32 accumulation.
- Direct cgeist conversion opts in with `CUDA2BANG_VECTORIZE_REDUCTIONS=1` for disjoint buffers. For moe_sum, the InfiniOps integration sets `POLYGEIST_GPU_KERNEL_BLOCK_SIZE=1` and `POLYGEIST_VECTORIZE_SIZE=1`. The emitter tiles 4096 contiguous columns in NRAM, rounds arithmetic widths to 64 lanes and copies only valid elements across the GDRAM boundary. Keep scalar fallback for non-unit column stride or unmatched IR.

### Working with multiple providers

InfiniOps selects block dimensions, shared memory, logical warp width,
batch arguments and optimization flags per provider in
`cmake/Cuda2Bang.cmake`. Reproduce the failing CMake command with its
original environment. Keep conversion fixes in the frontend, passes or
emitter. Leave InfiniOps CUDA sources and benchmark inputs unchanged.

- Check `lib/polygeist/Passes/ParallelLoopDistribute.cpp` for barrier
  distribution and `lib/NPU/Passes/NPUOptimization.cpp` for cooperative
  loop rewrites. Preserve exchange snapshots, active lanes, FP32 operation
  order and score/index tie breaking. Run `test_warp_arg.sh` with
  `RUN_MLU=1` when changing XOR reductions. Check NaNs, both tie directions
  and observable scores. For asynchronous transfers, ensure each consumer
  waits for its producer before reading or reusing NRAM.
- Match IR structure and prove layout and alias assumptions before emitting
  vector operations. Test unmatched and strided cases on the scalar path.
  Changes to emitted signatures also require matching launcher changes.
- Use the [integration test guide](test/cuda2bang/infiniops/README.md)
  for tile, shared memory, warp and indexing regressions. Rebuild the
  affected InfiniOps providers and run their original MLU cases. Record
  scalar paths and per-case Torch comparisons in the InfiniOps reports.

### Validation

Build `cgeist` before configuring InfiniOps so CMake can register the
executable as a dependency. For a translation failure, use the
[single-provider debugging steps](test/cuda2bang/infiniops/README.md#debugging-one-provider)
to recover the exact conversion flags and variant. For launch signature
changes, record the cvmcc commit in the matching InfiniOps change so
developers can reproduce the pair.

```bash
ninja -C build cgeist
bash test/cuda2bang/infiniops/test_vectorize.sh
bash test/cuda2bang/infiniops/test_map_guards.sh
bash test/cuda2bang/infiniops/test.sh
CUDA2BANG_VECTORIZE_REDUCTIONS=0 bash test/cuda2bang/infiniops/test.sh
```

The vectorization test checks a renamed kernel and rejects a column-dependent mask. The map guard test checks fallback on changed data flow and tie breaking. The standalone test compiles six data/index overloads with cncc. It defaults to vectorization and `CAMBRICON_ARCH=mtp_613` for MLU580-X4. Pass the InfiniOps root as the first argument and an optional output path as the second. Keep generated headers out of both source trees.

The standalone fixtures in `test/cuda2bang/infiniops/` use the original InfiniOps CUDA kernel. InfiniOps CMake calls the converter directly with its own instantiation unit and caster shim. Keep both sets of inputs compatible. After compiler changes, rebuild and reinstall InfiniOps with `WITH_CUDA2BANG=ON` and `CUDA2BANG_SCRIPT` pointing to this checkout's converter. Run `python -m pytest tests/test_moe_sum.py -q --devices mlu` from InfiniOps.

For a scalar versus vector moe_sum experiment, rebuild and reinstall with
`CUDA2BANG_VECTORIZE_REDUCTIONS` OFF and ON in turn. Run
`python test/cuda2bang/infiniops/bench.py` after each install on the same
MLU. This benchmark covers contiguous inputs without routing metadata.
Use the InfiniOps tests for masked and strided correctness.

For compiler comparisons across providers, keep the CMake options fixed.
Use the five benchmark commands in the sibling InfiniOps
`docs/cuda2bang.md` and collect three runs per build on the same card.
Compare the medians of synchronized event `hardware_time` in microseconds.
Check both the reference time and the generated kernel time when a case
crosses the 85% threshold.
