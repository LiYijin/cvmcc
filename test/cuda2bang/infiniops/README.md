# InfiniOps CUDA to BANG integration

Build cgeist from the cvmcc root and make cncc available on PATH. Run
the following checks from this directory with InfiniOps beside cvmcc.
The last three commands also execute generated code on an MLU.

```bash
bash test_tiles.sh
bash test_shared_fp8.sh
bash test_warp_ptx.sh
RUN_MLU=1 bash test_warp_exchange.sh
RUN_MLU=1 bash test_lane_selection.sh
RUN_MLU=1 bash test_index_div.sh
```

The tile tests cover vector and scalar paths, batched copies and short
loop unrolling. The warp fixtures check synchronization, broadcasts,
reduction order and ties. The division fixtures exercise the runtime
range guard. Use InfiniOps `docs/cuda2bang.md` for the complete provider
list, CMake configuration, original pytest cases and benchmarks.
The standalone fixture below checks moe_sum compilation. Its benchmark
uses the installed InfiniOps library.

## Masked column reduction on MLU

Build cgeist with `ninja -C build cgeist` from the cvmcc root. From this
directory, with InfiniOps next to cvmcc, run the following commands.

```bash
bash test_vectorize.sh
bash test.sh
```

The standalone test validates six overloads with cncc and only saves a
header when an explicit second argument is supplied. InfiniOps runs
`gen_bang_code.sh` directly at build time. Configure its Cambricon build
with Python bindings, `-DCAMBRICON_ARCH=mtp_613` for MLU580-X4,
`-DWITH_CUDA2BANG=ON` and `-DCUDA2BANG_SCRIPT=/absolute/path/to/cvmcc/test/cuda2bang/gen_bang_code.sh`.
For the scalar and vector benchmarks, configure with
`-DCUDA2BANG_VECTORIZE_REDUCTIONS=OFF` and then `ON`, rebuilding and
reinstalling before each run of `python bench.py`. Run
`python -m pytest tests/test_moe_sum.py -q --devices mlu` from InfiniOps.

The reduction optimization is opt-in for cgeist and enabled by default
in test.sh. Enable it only for disjoint buffers. The BANG emitter matches
a column loop around a masked FP32 sum with a column-independent predicate.
It emits one task per token, 4096 columns per tile, and a scalar branch
for non-unit input column stride. Only valid elements cross the GDRAM
boundary. Arithmetic rounds the lane count up to a multiple of 64.
The test checks a renamed kernel and rejects a column-dependent mask.

### Measurements

MLU580-X4, cncc 5.8.2 -O3, torch_mlu 1.35.1+torch2.14.0.
Times in microseconds per call on the same card, using MLU stream events
after five warmups, median of seven batches of 20 calls. Includes launch
gaps. Inputs are contiguous without routing metadata. The native torch
sum uses a preallocated output, as does InfiniOps. The last column uses
the test reference expression `x.float().sum(1).to(x.dtype)`, including
temporary allocations. All generated outputs were checked against CPU
FP32 accumulation followed by a cast.

| dtype | tokens × topk × hidden | scalar | vector | speedup | torch.sum | torch FP32 expression |
|---|---|---:|---:|---:|---:|---:|
| float16 | 8 × 2 × 512 | 190.85 | 7.25 | 26.3× | 10.30 | 29.25 |
| float16 | 128 × 4 × 4096 | 25956.65 | 40.25 | 644.9× | 10.95 | 33.40 |
| float16 | 1024 × 8 × 4096 | 411913.04 | 522.45 | 788.4× | 83.05 | 328.85 |
| bfloat16 | 8 × 2 × 512 | 190.80 | 7.20 | 26.5× | 10.20 | 29.45 |
| bfloat16 | 128 × 4 × 4096 | 25960.75 | 40.65 | 638.6× | 11.30 | 33.55 |
| bfloat16 | 1024 × 8 × 4096 | 411821.68 | 524.25 | 785.5× | 83.10 | 328.90 |
| float32 | 8 × 2 × 512 | 195.35 | 7.25 | 26.9× | 10.15 | 12.95 |
| float32 | 128 × 4 × 4096 | 25485.25 | 42.20 | 603.9× | 14.85 | 14.90 |
| float32 | 1024 × 8 × 4096 | 318041.41 | 550.45 | 577.8× | 133.25 | 133.50 |

## Logical warp exchanges

With CUDA2BANG_COOPERATIVE_WIDTH set, the inliner tags XOR and shift
partners with their logical segment width. After barrier distribution,
the NPU optimizer checks the lane ranges and private NRAM use chains.
It reads a stable snapshot directly for XOR, reuses an existing snapshot
for up/down shifts and hoists a uniform indexed broadcast. A common
butterfly distance can be updated once per warp. For a full FP32 XOR sum the
optimizer builds one balanced tree per warp and broadcasts its root.
For a guarded inclusive shuffle-up sum it computes each stage in descending
lane order, keeping the original addition pairs. Both transformations use
scalar SSA values. Partial sums and score/index selection keep their
per-lane behavior. Unmatched patterns keep the distributed exchange.
Only converged logical warps are supported.

For block reductions with an unsigned lane guard and a bounded right
shift, the optimizer limits each stage to the active prefix. In these
stages and shuffle loops it converts pure boolean comparison branches
into selects. Loads and conditional writes stay guarded. The selection
fixture checks tie breaking within and across two logical warps.

Run the standalone tests from the cvmcc root. The last two commands require
an MLU device, torch and torch_mlu. Without RUN_MLU the check only
translates and compiles the fixture.

~~~bash
bash test/cuda2bang/infiniops/test_warp_ptx.sh
RUN_MLU=1 bash test/cuda2bang/infiniops/test_warp_exchange.sh
RUN_MLU=1 bash test/cuda2bang/infiniops/test_lane_selection.sh
~~~


## Layout index arithmetic

Set CUDA2BANG_INDEX_DIV=1 for grid-stride maps that decode positions
using adjacent 64-bit remainder and quotient operations on the same
operands. The NPU pass reuses the quotient to form the remainder. The
emitter uses unsigned 32-bit division only when both values fit, and
keeps the original signedness for the wide division. This optimization
does not require a particular launch grid.

Run the signed and unsigned boundary tests from the cvmcc root.

~~~bash
RUN_MLU=1 bash test/cuda2bang/infiniops/test_index_div.sh
~~~

## Rectangular copies

CUDA2BANG_RECT_COPY=1 with CUDA2BANG_INDEX_DIV=1 enables the
rectangular copy matcher. Enable it for complete, non-overlapping
grid-stride maps over a valid rectangular descriptor with nonnegative
padding and independent input and output buffers. The matcher follows
the coordinate recurrence, validity mask and pointer selection. The
fast path distributes rows across tasks, retaining the scalar fallback
when the innermost strides are not both one. A tile holds 8192 elements.
The input and fill values are copied bitwise, including half and BF16.

## Batched copies and cooperative loops

The split-copy test opts into CUDA2BANG_SPLIT_PAIR=1. This extends the
batched byte-copy signature with two pointers and two byte counts (split
and total). A non-null alternate first pointer selects the second pair on
Z plane 1. Pass null pointers for ordinary strided Z batches.
The cooperative kernel checks also exercise short loop unrolling for
fixed XOR stages and two-output products. These stages remain scalar.
