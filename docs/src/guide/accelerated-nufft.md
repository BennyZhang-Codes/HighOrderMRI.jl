<script setup>
import NUFFTFigure from '../.vitepress/theme/NUFFTFigure.vue'
</script>

# Accelerated NUFFT

For each shared mode and receive coil, the forward NUFFT computes an FFT
on an oversampled Cartesian grid and interpolates the result at the
k-space locations sampled during the readout (gather). The adjoint spreads
the samples back onto the grid (scatter) before applying the adjoint FFT.

$$
\mathcal F \simeq G\,F_{\mathrm{os}}\,P,\qquad
\mathcal F^H \simeq P^H\,F_{\mathrm{os}}^H\,G^H .
$$

Here $\mathcal F$ denotes the [stacked Fourier operator](/theory/symbols#encoding-matrices-and-operators).
$P$ includes window correction and padding, $F_{\mathrm{os}}$ is the
oversampled FFT and $G$ interpolates to the sampled k-space locations.
LowRank folds the [centre correction](/theory/encoding-model#nfft-sign-and-centring)
into the temporal factors separately.
Pruned VkFFT skips calculations for zero padding and unused output regions.
The FFT grid, trajectory, interpolation support, shared modes and receive
coils stay the same.

## Method overview

<NUFFTFigure />

**Figure 1. Forward and adjoint NUFFT for one mode and coil.** Read the
top row from left to right and the bottom row from right to left. Gather
interpolates Cartesian grid values $a_j$ (orange) at each sample $u$ (blue).
Scatter adds each sample value $b_u$ to nearby grid nodes using conjugated
weights. The sketch shows four neighbours for clarity. The interpolation
window determines the actual support.

## Choose the execution path

| Use case | Execution settings | FFT and interpolation |
| --- | --- | --- |
| Standard shared operator | `normal_method=:standard`, no native options | Active NFFT backend |
| Batch coils on one GPU or within a coil group | `:batched`, `:single` or `:channel` | cuFFT and Julia CUDA kernels |
| Native coil batches | `:batched` with `fft=:vkfft_pruned` in `normal_options` | Pruned VkFFT and native kernels |
| Native rank workers | `:standard`, `normal_distribution=:auto` or `:rank`, full ADC batch and `fft=:vkfft_pruned` | Pruned VkFFT with single-coil or [four-coil interpolation](#four-coil-rank-workers) |

The last three paths require 3D Float32 CUDA shared factors and the
NonuniformFFTs 0.9.6 extension. Load it in the active Julia environment
and select the backend **before** constructing the operator.

```julia
using HighOrderMRI, CUDA, AbstractNFFTs, NonuniformFFTs
AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
```

## Build the native resources

Only the two Pruned VkFFT paths require a local build. From the package
root, set the header and toolkit directories and the GPU architecture
for your machine. The example uses `sm_86`.

```bash
export HIGHORDERMRI_RESOURCES="$HOME/highordermri-resources"
HIGHORDERMRI_VKFFT_INCLUDE=/path/to/VkFFT/vkFFT \
HIGHORDERMRI_CUDA_TOOLKIT=/usr/local/cuda-12.4 \
HIGHORDERMRI_NATIVE_ARCH=sm_86 \
bash deps/pruned_fft/build.sh "$HIGHORDERMRI_RESOURCES"
```

Start Julia from that shell. The build produces `highorder_native.ptx`
and `libhighorder_vkfft.so`. Keep the build metadata with the benchmark.
See `deps/pruned_fft/README.md` for the tested header revision and the
[API restrictions](/reference/highorderlowrankop#experimental-pruned-fft-combination)
for compatible plans. Loading the package never compiles these files.

## Coil batches

Set `normal_method=:batched` to process several receive coils together
on one GPU (`normal_distribution=:single`) or within each coil group
(`:channel`). The default is `:standard`. Batching preserves the Incremental
Shared or Direct Shared factors, NUFFT interpolation support and FFT grid.
Set `normal_coil_batch_size` to `2`, `4` or `8`. Larger batches can require
more GPU memory.

On one GPU, the normal operator and cached adjoint run without transferring
intermediate results to the host. With multiple GPUs, the host
[sums the coil contributions](/guide/multi-gpu).

See [batched CUDA execution](/reference/highorderlowrankop#optional-batched-cuda-execution)
for details on loading the extension and selecting a compatible backend.
To measure the speedup from batching, keep readout sampling, Q refitting
and weighted final compression fixed.

For a 3D Float32 shared operator, the following settings keep the
master factors and coil maps on the host and load only local coils on
each GPU. Pass `execution...` together with the physical inputs and
any basis options in your existing constructor.

```julia
resources = ENV["HIGHORDERMRI_RESOURCES"]
native = (fft=:vkfft_pruned, channel_storage=:local,
          native_ptx=joinpath(resources, "highorder_native.ptx"),
          vkfft_library=joinpath(resources, "libhighorder_vkfft.so"),
          coefficient_cache_bytes=0)
cooperative = (; native..., gather=:cooperative)
execution = (; arrayType=CuArray, gpus=[0, 1], normal_distribution=:channel,
             normal_method=:batched, normal_coil_batch_size=4,
             normal_options=cooperative)
```

Use `normal_options=native` for the original gather. The cooperative version
assigns four threads to each sample within a coil. The four coils in the
FFT batch use separate CUDA blocks and share one point table per worker.
The adjoint uses the same scatter kernel in both cases.
`coefficient_cache_bytes` limits only the scatter cache. Each worker
caches the coefficients only if the full cache fits that budget.

## Rank workers

For 3D Float32 shared factors, the optional NonuniformFFTs 0.9.6 CUDA path can
reuse the worker's FFT grid, fuse the masked image operations with padding and
cropping, and share one interpolation table between both directions. Build the
[native resources](/reference/highorderlowrankop#experimental-pruned-fft-combination)
and select the backend after loading HighOrderMRI. For an existing Weighted CUR
problem with `kspha` of size `(nTerm, nSam, nDyn)`, three visible GPUs and a
complex image `x` on GPU 0, use the following settings.

```julia
using HighOrderMRI, CUDA, AbstractNFFTs, NonuniformFFTs
AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())

resources = ENV["HIGHORDERMRI_RESOURCES"]
op = HighOrderLowRankOp(grid, kspha, times; fieldmap, csm, mask,
    arrayType=CuArray, gpus=[0, 1, 2], method=:direct_shared, strategy=:global,
    policy=:weighted_cur, epsilon_H=0.01, adaptive_options=(; spatial_storage=:packed24),
    normal_sample_batch_size=size(kspha, 2)*size(kspha, 3),
    normal_options=(fft=:vkfft_pruned,
        native_ptx=joinpath(resources, "highorder_native.ptx"),
        vkfft_library=joinpath(resources, "libhighorder_vkfft.so")))
signal = try
    op * vec(x)
finally
    close(op)
end
```

Here `normal_distribution=:auto` and `normal_method=:standard` select
`schedule=:coil_rank`. With at least three coils and three modes, GPU 0
processes the first block of modes for every coil. GPUs 1 and 2 alternate
coils for the remaining modes.
Specify `normal_distribution=:rank` without a schedule for the original partition.

The interpolation table depends on the sample order and FFT grid.
For smaller ADC batches, set `normal_distribution=:rank` and omit
`normal_options`. Each single-coil pruned worker needs about 80 bytes per
ADC and 12 bytes per masked voxel for the tables, plus tile indices,
temporary storage, the NUFFT plan and the usual rank buffers.
Check each device separately.

For single-coil interpolation, use a half-support of 3 and oversampled axes of length 13–32766.
Both the total oversampled grid size and `20 * nSam * nDyn` must be
strictly below `typemax(Int32)`. The optional
[coil and rank schedules](/guide/multi-gpu#pruned-fft-on-rank-workers)
partition the work differently. With only two workers they can reduce to
an ordinary split. Omit the coil-batch cache keyword for these schedules.

### Four-coil rank workers

To process four coils in each FFT batch, replace `normal_options` in the
rank example above with the following tuple. Keep `normal_method=:standard`
and one batch of all ADC samples. Rebuild the PTX for the fused kernels.

```julia
normal_options = (fft=:vkfft_pruned, schedule=:coil_rank_batched,
    native_ptx=joinpath(resources, "highorder_native.ptx"),
    vkfft_library=joinpath(resources, "libhighorder_vkfft.so"),
    coefficient_cache_bytes=1 << 30)
```

This [schedule](/guide/multi-gpu#pruned-fft-on-rank-workers) requires at least
two GPUs, at least two modes, a coil count divisible by four and half-support 3.
The batch size is fixed at four regardless of `normal_coil_batch_size`.
The four oversampled grids together must contain fewer than `typemax(Int32)`
complex values per GPU. Both `18 * nSam * nDyn` and `12 * P` must fit in
`Int32`, where `P` counts ADC–tile pairs. The cache budget above allows up
to 1 GiB per GPU. Setup fails if the full scatter coefficient table exceeds
the budget. See the
[memory estimates](/guide/performance#shared-factor-storage).

For fixed-rank W-CUR with Packed24 storage, the four-coil schedule can
prepare FFT grids and pinned transfer buffers while the CPU gathers coil
maps and builds the phase features. With dense host arrays and no separate
concomitant terms, all coils use the same mask indices. The first columns
of the temporal and spatial feature matrices pair sample time with static
off-resonance. The remaining columns pair the residual field coefficients
with their spherical harmonics. The general input path also handles
concomitant fields.

## Check the change

Keep the low-rank factors, grid, interpolation support and data weights
fixed. Compare [forward, adjoint and weighted normal products](/guide/validation#operator-level-checks)
before comparing reconstruction times. A change to the oversampling ratio or
window width needs a separate accuracy check. The parent owns the worker
plans and CUDA modules. Call `close(op)` after the last use, including
failed solves.
