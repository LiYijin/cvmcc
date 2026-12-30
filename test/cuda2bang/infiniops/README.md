# InfiniOps CUDA to BANG integration

Build cgeist from the cvmcc root and make cncc available on PATH. Run
the following checks from this directory with InfiniOps beside cvmcc.
The last four commands also execute generated code on an MLU.

```bash
bash test_tiles.sh
bash test_map_guards.sh
bash test_vectorize.sh
bash test.sh
CUDA2BANG_VECTORIZE_REDUCTIONS=0 bash test.sh
bash test_shared_fp8.sh
bash test_warp_ptx.sh
RUN_MLU=1 bash test_warp_exchange.sh
RUN_MLU=1 bash test_lane_selection.sh
RUN_MLU=1 bash test_warp_arg.sh
RUN_MLU=1 bash test_index_div.sh
```

The tile tests cover vector and scalar paths, batched copies and short
loop unrolling. They also check row and input caches, rejection of a
non-affine column permutation, persistent blocks, head fusion, grouped
dots and their non-vectorized paths. Additional tests check projected
column sums, non-adjacent quotient/remainder pairs, per-column selection
caches and striped INT8 packing. A changed rounding bias must prevent
the packing rewrite. The map guard tests change the tie break, comparison,
index and arithmetic on temporary fixtures and require fallback. The warp fixtures check synchronization, broadcasts,
reduction order and ties. The division fixtures exercise the runtime
range guard. Use InfiniOps `docs/cuda2bang.md` for the complete provider
list, CMake configuration, original pytest cases and benchmarks.
The standalone fixture below checks moe_sum compilation. Its benchmark
uses the installed InfiniOps library.

## Debugging one provider

Start with the Ninja build directory used for InfiniOps. This example
selects the 32-lane gate variant. Most providers omit the width directory.
Run from the cvmcc root with the sibling checkout configured for that provider.

```bash
build_dir=../InfiniOps/build-mlu
target=src/cuda2bang/moe_fused_gate/32/kernel_generated.h
ninja -C "$build_dir" -t commands "$target" | tail -n 1
ninja -C "$build_dir" -v "$target"
```

The first command prints the rule even for an up-to-date header. For an
IR dump, repeat the converter part in the variant's build directory with
the printed environment and `-v -o debug.mlu input.cu`. Leave the published
header under CMake control. Rebuild and reinstall InfiniOps after the fix.

| Symptom | Where to look | Regression check |
| --- | --- | --- |
| Repeated private copies or scans | `forwardLaneRecord`, `trimGuardedScan`, `removeDeadScans` and `cacheRowScan` in `NPUOptimization.cpp` | `test_tiles.sh` and InfiniOps `check_cuda2bang_groups.py` |
| Wrong index on ties or unordered scores | `hoistWarpDistance` in the pass and `WarpArg` in `NPUToCppTranslation.cpp` | `test_warp_arg.sh` with `RUN_MLU=1` |
| Corrupted in-place rotations | Grouped loads, conversions and stores in `FloatTile` | InfiniOps `check_cuda2bang_precision.py` |
| A changed predicate still vectorizes | `LinearMap`, `PrefixSelection` and `ScaledRows` | `test_map_guards.sh` |

## Row and column operations

For `CUDA2BANG_FUSE_Y=1`, independent dense row loads use asynchronous
DMA. The first consumer waits before conversion or arithmetic. An invariant
row used only as a right-hand vector multiplier can use
`__bang_cycle_mul` at multiples of 64 elements. Other widths retain the
explicit NRAM broadcast. Dense grouped stores use separate packing buffers.
Wait for computation with `__sync_compute()` before starting each asynchronous
write and use `__sync()` before reusing buffers. An I/O-only barrier left
incorrect results in the in-place rotary check on MLU580-X4. The launcher
must guarantee disjoint output elements and a group size within 4096
elements when it combines multiple rows.

- `CUDA2BANG_COLUMN_GRID=1` requires two batched buffers and appends
  column stride, reduction stride and row count to the launch signature.
  The caller provides a valid affine projection or passes zero rows to
  keep the ordinary CUDA addressing. The emitter checks grid-stride
  coverage, a direct FP32 addition and the store epilogue.
- `CUDA2BANG_VECTORIZE_STRIPES=1` extends `CUDA2BANG_STAGE_ROWS=1` for
  absolute maximum and symmetric INT8 rounding. Zero the partial tile
  in bytes before DMA and include only valid elements in the writeback.
- `CUDA2BANG_CACHE_SELECTION=1` reuses membership and normalized scores
  for independent rows with at most 4096 candidates. The caller guarantees
  non-overlapping prefix entries and immutable inputs and stride pairs.
  A stable argmax with a smaller-index tie break computes scores once.
  The reduction uses a padded maximum followed by equality and the
  first matching lane. Padding and selected lanes use the initial value.
  Other prefix comparisons keep the membership cache.
- `CUDA2BANG_STAGE_MAP=1` accepts independent grid-stride maps. A
  one-axis layout with a common linear coordinate can use contiguous
  task ranges and strided DMA. Exact in-place maps are supported.
  The two-axis version recognizes row and column scaling of an FP32
  matrix with optional bias, requiring disjoint buffers. It verifies the
  flat index, quotient, remainder and multiplication order. Dense rows
  up to 4096 columns are vectorized. Other layouts take the original loop.
- `CUDA2BANG_PARTITION_LANES=<width>` requires an independent terminal
  lane loop with one global atomic add. Replicating the setup must be safe.
  Each task has private staging and no setup operation may publish a result.
  Multiply grid Y by the positive group count and pass that count as the
  last int32 argument. Each task runs one congruence class of lanes.
  WNA16 uses width eight and groups of 1, 2, 4 or 8.

Use InfiniOps `scripts/check_cuda2bang_stripes.py` and
`scripts/check_cuda2bang_maps.py` for stable ties, high-word ID comparisons,
tail stores, in-place pointwise maps, matrix layouts and lane partitions.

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
It emits one logical block per token with 4096 columns per tile and a
scalar branch for non-unit input column stride. InfiniOps enables
`CUDA2BANG_PERSISTENT_X=1` and passes the token count as the last
argument. The standalone fixture retains the original signature. Only valid elements cross the GDRAM
boundary. Arithmetic rounds the lane count up to a multiple of 64.
The test checks a renamed kernel and rejects a column-dependent mask.

### Device timing

The current benchmark synchronizes the end event and divides
`start.hardware_time(end)` in microseconds by the batch size. Use the
same event API and physical MLU for both builds. The InfiniOps conversion
guide records the current 48-provider results and launcher contracts.
The grouped dot, persistent X and fused Y options change kernel arguments.
Rebuild the matching launchers whenever enabling these options.

### Historical measurements with elapsed_time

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
scalar SSA values. Only converged logical warps are supported.

For index-only XOR reductions, `WarpArg` checks the pair of score and key
selects, the direction of each comparison, the private buffers and the
halving distance. When the first distance equals half the warp width and
every FP32 score is ordered, a single pass picks the key and broadcasts it.
A NaN or another initial distance uses the distributed exchange. Observable
scores also keep the original path because tied scores can differ in the
sign of zero. The device fixture compares both tie directions against the
per-lane butterfly for full and partial distances, infinities and NaNs.

The optimizer forwards private struct fields across equal lane ranges
only when an invariant initialization dominates later reads. It can trim
a guarded scan if every inactive iteration forwards all accumulators.
A scan over a private matrix can reuse the score and key of an unchanged
row across rounds. The first round starts with all rows dirty. Every
visible write invalidates the corresponding row. Escaping storage and
unrecognized effects prevent reuse. Dead spill cycles can be dropped when
their data flow never reaches a branch, an address or an observable result.

For block reductions with an unsigned lane guard and a bounded right
shift, the optimizer limits each stage to the active prefix. In these
stages and shuffle loops it converts pure boolean comparison branches
into selects. Loads and conditional writes stay guarded. The selection
fixture checks tie breaking within and across two logical warps.

Run the standalone tests from the cvmcc root. The last three commands require
an MLU device, torch and torch_mlu. Without RUN_MLU the check only
translates and compiles the fixture.

~~~bash
bash test/cuda2bang/infiniops/test_warp_ptx.sh
RUN_MLU=1 bash test/cuda2bang/infiniops/test_warp_exchange.sh
RUN_MLU=1 bash test/cuda2bang/infiniops/test_lane_selection.sh
RUN_MLU=1 bash test/cuda2bang/infiniops/test_warp_arg.sh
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
