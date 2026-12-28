# Experimental pruned FFT execution

This opt-in backend supports 3D Float32 shared factors and NonuniformFFTs 0.9.6
on CUDA. The coil-batched path combines native scatter and gather
with a loop-unroll factor of 9, VkFFT pruning of known FFT padding, compact image
padding, and an optional budgeted Float32 coefficient cache. Both execution
paths preserve factor construction, the FFT grid, weights and normalization.

Build resources explicitly from the package root; package loading never invokes
the compiler:

```bash
HIGHORDERMRI_VKFFT_INCLUDE=/path/to/VkFFT/vkFFT \
HIGHORDERMRI_CUDA_TOOLKIT=/usr/local/cuda-12.4 \
HIGHORDERMRI_NATIVE_ARCH=sm_86 \
bash deps/pruned_fft/build.sh /path/to/experiment/resources
```

The tested VkFFT revision is `066a17c17068c0f11c9298d848c2976c71fad1c1`.
The bridge retains its internal experimental C ABI names. Build metadata records
source/header/binary hashes and compiler flags. Resources are local experiment
outputs, not portable release artifacts. No prebuilt binary is stored here.

## Coil batches

Pass these options to `HighOrderLowRankOp`, together with existing physical and
factor-construction parameters:

```julia
normal_method=:batched,
normal_options=(
    fft=:vkfft_pruned,
    native_ptx="/path/to/experiment/resources/highorder_native.ptx",
    vkfft_library="/path/to/experiment/resources/libhighorder_vkfft.so",
    coefficient_cache_bytes=1 << 30,  # Per worker; zero disables the cache.
),
```

Batch sizes 2, 4 and 8 are built. A cache is allocated only when its exact
size fits the supplied budget; the worker's execution object records the actual
cache bytes. No interpolation coefficients are quantized. The noncached native
scatter remains available. Parent `close(op)` synchronizes each worker and
closes the foreign FFT plan and native module before stopping its workers.

With `normal_distribution=:channel` on multiple GPUs, set
`channel_storage=:local` inside `normal_options` to keep host masters. Each
worker receives the full factors and only its own coil maps. To use a
four-thread gather, rebuild the PTX, set `normal_coil_batch_size=4` and also
add `gather=:cooperative` inside `normal_options`. The scatter and coefficient
cache are unchanged. The extra point table has the same layout and index
limits as the rank kernels below. Omit both options for the original path.

## Rank sharding

Rebuild the PTX with the same command above. Select the NonuniformFFTs backend
before constructing the operator. Use these keywords for one coil at a time
with a single batch of all ADCs on each rank worker.

```julia
normal_distribution=:rank,
normal_method=:standard,
normal_sample_batch_size=nSam*nDyn,
normal_options=(
    fft=:vkfft_pruned,
    native_ptx="/path/to/resources/highorder_native.ptx",
    vkfft_library="/path/to/resources/libhighorder_vkfft.so",
),
```

The two native kernels `rank_gather4` and `rank_output216` reuse the same
point table. It stores two indices and 18 window values per ADC. Each worker
also stores three words per masked voxel for fused pad/crop. The single-coil
rank kernels require half-support
3, FFT axes from 13 to 32766, and signed 32-bit grid and point-table offsets.
The original rank reduction combines the signal before weighting and applying
the adjoint. Omit `normal_options` to retain standard rank execution with
arbitrary supported sample batches.

Omit `normal_distribution=:rank` above to use the multi-GPU default,
`normal_distribution=:auto` with `schedule=:coil_rank`. To choose a schedule
explicitly and stream coil maps in windows of up to four, add `schedule=:balanced`,
`:coil_rank` or `:coil_rank_compact` inside the rank `normal_options` above.
These schedules apply time factors during interpolation, request a VkFFT
thread target of 512 and prefetch coil maps as slots become available.
Set `normal_distribution=:rank` without `schedule` to keep the original partition, kernels and thread target
of 256. See the
[multi-GPU guide](../../docs/src/guide/multi-gpu.md#pruned-fft-on-rank-workers)
for factor replication and pinned memory costs.

These single-coil schedules use two independent memory optimizations.

- If each oversampled axis has at most 1024 points, `rank_gather4_q_packed`
  and `rank_output216_q_packed` read the three interpolation origin indices
  from the point record (10 bits each). This frees the 8-byte-per-ADC scratch
  buffer after reordering the time factors. Larger grids or PTX missing either
  packed kernel use `rank_gather4_q` and `rank_output216_q` with separate
  origins. Rebuild the PTX if it lacks the required pair.
- For ascending mask indices and the standard centered index map, a bitmap
  lets the forward padding kernel write the source grid without clearing the
  entire FFT buffer. It costs one 64-bit word per 32 source voxels plus a
  guard word. Other layouts or insufficient memory in the allocation check
  retain the full clear and indexed writes.

### Four-coil rank schedule

For [four-coil rank workers](../../docs/src/guide/accelerated-nufft.md#four-coil-rank-workers),
add `schedule=:coil_rank_batched` and `coefficient_cache_bytes=1 << 30` to
the rank example's `normal_options`. Keep `normal_method=:standard` and one
full ADC batch. Rebuild the PTX for `native_gather_u9_4_q` and
`native_spread_coeffs_4_q`. These kernels apply time factors while
interpolating four coils together. The schedule requires at least two GPUs,
two or more modes, a coil count divisible by four and half-support 3.
Each GPU needs four FFT grids and the full scatter coefficient table.
If the table exceeds the per-worker budget, setup reports the required bytes.

## Validation

Missing files, unsupported configurations and plan failures throw errors. The
options do not silently change the NUFFT library or select a coarser model.
`normal_options=(;)` retains Julia kernels and cuFFT, and `normal_method` still
defaults to `:standard`.

Native window and coefficient offsets must fit Int32; unsupported ranges are
rejected before allocating the native metadata. The opt-in GPU tests in
`test/LowRank/Execution/pruned_normal.jl` cover independent FP64 FFT sums,
weighted normals and adjoints, coil tails, multiple GPUs, cross-context close,
and recovery from failed native setup. `test/LowRank/Execution/rank_pruned.jl`
compares dense and Packed24 factors against the standard rank path, including
repeated points, partial tiles, weighted RHS and cross-rank terms.
`test/LowRank/Execution/rank_batched.jl` checks the four-coil schedule,
weighted products, setup failures and cleanup.
`test/LowRank/Execution/channel_pruned.jl` checks both gathers against
full-grid products, host and device inputs, coil tails and worker cleanup.
Run the test suite in an environment
with NonuniformFFTs 0.9.6 installed, setting `HIGHORDERMRI_TEST_PRUNED_NORMAL=true`,
`HIGHORDERMRI_NATIVE_PTX` and `HIGHORDERMRI_VKFFT_LIBRARY` to the built resources,
and `HIGHORDERMRI_TEST_GPUS` to at least two visible CUDA device IDs.
