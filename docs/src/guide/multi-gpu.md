# Multi-GPU execution

HighOrderMRI.jl can distribute operator construction and reconstruction over
several NVIDIA GPUs. These stages use different decompositions. Choose the
reconstruction strategy according to the arrays that must fit on each device;
the sum of the GPUs' memory capacities does not establish that an operator fits.

For `HighOrderLowRankOp`, `rsvd_distribution` selects how the factors are built,
and `normal_distribution` selects how the completed operator is evaluated during
iterative reconstruction. The default reconstruction strategy is `:single`.

## Choose a decomposition

| Operator and stage | Selection | Distributed work and storage |
|:--|:--|:--|
| Explicit legacy encoding | `HighOrderExplicitOp(...; implementation=:kernel, backend=:legacy)` | Masked voxels; each worker retains its spatial rows. |
| Explicit resident encoding | `backend=:direct`, `:blocked`, `:cached`, or `:cached_full` | Samples; each worker retains all masked voxels and coils for its sample range. |
| Low-rank rSVD setup | `rsvd_distribution=:voxel` | Masked voxels during factor construction and shared-basis updates. |
| Weighted CUR setup | `policy=:weighted_cur` with `arrayType=CuArray` and `gpus` | Temporal and spatial projection tiles across the listed devices. |
| Low-rank reconstruction | `normal_distribution=:single` | CPU execution with `arrayType=Array`, or primary-GPU execution with `CuArray`. |
| Low-rank reconstruction | `normal_distribution=:channel` | Receive coils; shared temporal and spatial factors are retained in full on each worker. |
| Low-rank reconstruction | `normal_distribution=:rank` | Distribute shared factor columns. Workers keep subsets of the coil maps or stream them from the host with an optional [coil and rank schedule](#pruned-fft-on-rank-workers). |
| Low-rank reconstruction | `normal_distribution=:readout` | Independent readouts; requires `method=:per_readout`. |

For the same completed low-rank factors, changing to a compatible execution
decomposition redistributes their evaluation without introducing another
low-rank truncation. The rank and phase model stay fixed, while floating-point
reduction order can change. The layout requirements below still apply.

Factor construction is a separate stage. Changing the rSVD distribution,
backend or voxel partition can change the randomized sketch, resulting factors
and final shared rank, even with the same base seed. Keep factor construction
fixed when comparing execution strategies. See
[Low-rank shared subspace](/theory/low-rank) for the approximation and
reproducibility conditions.

## Runtime requirements

Start Julia with enough default threads for the selected workers. For example,
to expose two physical GPUs and provide two worker threads plus a coordinator:

```bash
CUDA_VISIBLE_DEVICES=0,1 julia --threads=3 --project=.
```

Device IDs in `gpus` are zero based and relative to `CUDA_VISIBLE_DEVICES`.
With `CUDA_VISIBLE_DEVICES=4,5`, use `gpus=[0, 1]` to select physical GPUs 4
and 5. The public low-rank constructor uses `first(gpus)` as the primary GPU,
which holds the solver vectors. It does not expose a separate `primary_gpu`
keyword.

Check CUDA before constructing an operator:

```julia
using CUDA

CUDA.functional() || error("CUDA is not functional")
collect(CUDA.devices())
```

Provide at least one default Julia thread per active GPU worker for effective
concurrent submission; an additional coordinator thread is useful. Fewer threads
can serialize transfers and kernel submission. GPU IDs must be unique.

## Legacy explicit encoding: voxel decomposition

`HighOrderExplicitOp` uses voxel decomposition with the default `backend=:legacy`.
Each GPU retains its field-map values, basis rows, coil-map rows, and workspaces.
Partial forward signals are summed on the host; adjoint voxel results are
gathered into their original masked positions. This backend uses CPU solver
storage.

## Resident explicit encoding: sample decomposition

For resident solver storage and sample decomposition, select a resident backend:

```julia
op = HighOrderExplicitOp(grid, kspha, times; implementation=:kernel,
    fieldmap, csm, mask,
    gpus=[0, 1],
    backend=:blocked,
    phase_backend=:gemm,
    gemm_backend=:cublas,
    block_size=1024,
    phase_cache_bytes=0,
)
```

The first selected GPU owns the solver vectors. Each worker evaluates its
contiguous sample range using the complete masked spatial model and all coils.
The input image and partial output images pass through reusable host buffers;
GPU peer access is not required. Forward samples are assembled in their original
order, while adjoint and normal image contributions are summed.

`:blocked` reuses each complex phase block in both products of the weighted
normal. `:direct` evaluates the direct kernels. `:cached` and `:cached_full`
retain all local phase rows; `:cached_full` also uses a full sample-by-coil
workspace. With `:blocked`, `phase_cache_bytes` optionally retains a prefix of
complete phase blocks on each GPU. Its default is zero. The cache budget counts
complex phase entries, so include model arrays, scratch, solver storage, and
library workspaces when checking memory on every device.

Pass GPU data and weights to `recon_HOOp` for resident execution. Call `close(op)`
after the final use; the wrapper does not release resident explicit operators.
See [Choose an operator](/guide/operators) for backend settings.

## Low-rank setup: voxel-distributed rSVD

Use these constructor keywords to build local low-rank factors on voxel shards:

```julia
setup_options = (;
    arrayType=CuArray,
    gpus=[0, 1],
    rsvd_backend=:kernel,
    rsvd_finalize=:gram,
    rsvd_distribution=:voxel,
)
```

Pass `setup_options...` to `HighOrderLowRankOp` together with the model inputs.

For readout $i$, let $H_i$ be the residual phase matrix. Voxel distribution
partitions its columns and the corresponding rows of the random test matrix:

$$
H_i\Omega_i = \sum_g H_{i,g}\Omega_{i,g},
\qquad
B_i^H B_i = \sum_g B_{i,g}^H B_{i,g},
\qquad B_i = H_i^H Q_i.
$$

The sample-domain sketches and small Gram contributions are reduced on the host.
Large spatial factors and the incremental shared basis remain voxel distributed
during setup. The completed shared factors are gathered into host arrays. By
default, `:single` and `:channel` then place them on the primary GPU.
Rank distribution and [local coil storage](#local-coil-storage) retain the
masters in host RAM. Rank workers upload only their own columns.

Explicit `rsvd_distribution=:voxel` requires CUDA, a nonempty list of unique GPU IDs,
`rsvd_finalize=:gram`, and `rsvd_backend=:kernel` or `:chunked`.
Explicit voxel setup accepts a single GPU; the number of selected devices
must not exceed `count(mask)`. With `rsvd_distribution=:auto`, voxel distribution is selected for CUDA with
multiple GPUs, the kernel backend, and Gram finalization. The chunked backend
requires explicit `:voxel` selection.

The fused kernels process sketch columns in batches of at most 16. This is a
kernel launch detail, not a rank limit: the sketch-width bound is
`L_rank + rsvd_oversample <= min(nSam, nVox)`. `rsvd_chunk` bounds the voxel
blocks used by the chunked implementation; it does not control reconstruction
sample batches.

### Optional no-add check during shared-basis construction

`shared_noadd_check=false` is the default. Set it to `true` only with
voxel-distributed shared rSVD (`method=:incremental_shared`,
`method=:incremental_shared`, CUDA and Gram finalization). It is independent of
whether reconstruction later uses `:single`, `:channel`, or `:rank`.

The update still computes the projection coefficients and the residual after
both orthogonalization passes. It then accumulates the residual's squared norm
in FP64. If that energy is safely below the allowance from `shared_basis_tol`,
the existing basis needs no new columns and the update skips residual-Gram
construction and its eigendecomposition. Cases near the threshold, non-finite
energy, or an insufficient numerical guard use the original Gram-based path.
The initial update also uses the original path because no shared basis exists.

This option does not loosen the tolerance, truncate the requested local rank, or
replace the projection. On the early-return path, the reported relative error
uses the full residual norm; it can differ from the original diagnostic, which
discards tiny residual eigenvalues. That diagnostic difference does not feed
back into factor construction. The option affects setup work, not CG batching
or the GPU communication strategy.

## Iterative reconstruction: channel-distributed normal operator

Select `normal_distribution=:channel` on a CUDA operator with at least two GPUs.
Each worker evaluates its assigned coils using the full shared `q` and `basis`.
For coil groups $\mathcal C_g$ and diagonal sample weights $W$,

$$
A^H W^H W A x
= \sum_g \sum_{c\in\mathcal C_g} A_c^H W^H W A_c x.
$$

The input image is broadcast through host memory, and the workers' image
contributions are summed and returned to the primary GPU. By default the backend is created
lazily on the first normal-operator request. Once it exists, shared-basis GPU
adjoints also reuse the channel workers, including the solver's initial
right-hand side. A standalone adjoint before backend creation uses the primary
GPU.

By default, the primary worker uses views of the source operator's
storage; the other workers receive copies. Coil maps are partitioned. Adding
workers therefore reduces coil-map storage per worker but does not reduce the
full shared-factor storage required on each GPU. For independent per-readout
factors, `:cpu` or `:regenerate` storage instead uses bounded GPU queues.

### Optional batched execution within each coil group

`normal_method=:batched` keeps this coil partition and uses batched cuFFT and
Julia CUDA kernels within each worker. It also supports one GPU with
`normal_distribution=:single`. It requires shared 3D Float32 CUDA factors and
the optional NonuniformFFTs 0.9.6 extension. The default remains `:standard`.
The setting applies to Incremental Shared and Direct Shared factors without changing them,
the NUFFT support, or the FFT grid. `normal_coil_batch_size=2`, `4`, or `8`
controls the batch workspace; larger batches can require more GPU memory.
The single-GPU path avoids host staging for its normal and cached adjoint.
Multiple GPUs retain the host-staged reduction described above.

See [batched CUDA execution](/reference/highorderlowrankop#optional-batched-cuda-execution)
for the extension/backend distinction, initialization example and supported
combinations. Readout sampling, Q refitting and weighted final compression
are separate construction options; keep them fixed when measuring execution
speedups.

### Local coil storage

For large 3D problems, the complete coil maps and a separate single-transform
plan can consume much of the primary GPU's memory. With `channel_storage=:local`,
the parent keeps the shared factors, mask and coil maps on the host. Each
worker, including the primary, uploads all modes and just its assigned coil
maps. Both dense and Packed24 spatial factors are supported. Each card must
still fit the full factors, FFT workspace, interpolation tables and local data.

Select the [NonuniformFFTs backend and build the native resources](/reference/highorderlowrankop#experimental-pruned-fft-combination)
first. For a 3D Float32 shared operator, add these execution settings to the
existing constructor keywords. The resource paths below refer to local build
outputs.

```julia
native = (fft=:vkfft_pruned, channel_storage=:local,
          native_ptx=ENV["HIGHORDERMRI_NATIVE_PTX"],
          vkfft_library=ENV["HIGHORDERMRI_VKFFT_LIBRARY"],
          coefficient_cache_bytes=8 << 30)
cooperative = (; native..., gather=:cooperative)
execution = (; arrayType=CuArray, gpus=[0, 1], normal_distribution=:channel,
             normal_method=:batched, normal_coil_batch_size=4,
             normal_options=cooperative)
op = HighOrderLowRankOp(grid, kspha, times; fieldmap, csm, mask, execution...)
```

Use `normal_options=native` for the original gather. The cooperative version
assigns four threads to each sample within a coil. The four coils in the
FFT batch use separate CUDA blocks and share one point table per worker.
The scatter is unchanged. The coefficient
budget applies only to the scatter cache. It does not cap total memory.

A forward, adjoint or normal call can start the workers. A bare adjoint
applies no sample weights. The first normal call fixes the weights until the
backend is released. With CGNR and `NoNormalization()`, [`recon_HOOp`](/reference/recon-hoop)
also accepts raw data and weights on the CPU. Workers weight their own coils
and sum the backprojections on the host. The solver vectors stay on the
primary GPU.

## Rank-distributed shared execution

Select `normal_distribution=:rank` when shared-factor replication is the memory
constraint. Both construction paths require `arrayType=CuArray`, at least two
unique GPU IDs and shared spatial factors. Incremental Shared setup additionally
requires:

- `method=:incremental_shared` (the default);
- voxel-distributed rSVD, either explicit `:voxel` or eligible `:auto`;
- `rsvd_finalize=:gram` and a compatible kernel or chunked setup backend.

Direct Shared (Global strategy) instead uses
`method=:direct_shared, strategy=:global` with
`epsilon_H`, `global_basis_tol=nothing` and `rsvd_distribution=:auto` or
`:single`. The default Global policy builds on the primary device. Dual
Region and Weighted CUR can use the listed devices for factor projection.
In rank-distributed execution, both assemble the spatial master on the host.
Weighted CUR also assembles the rounded temporal master on the host before
fitting the spatial coefficients. See the
[Global policy guide](/guide/direct-shared-global) and the
[Weighted CUR example](/guide/weighted-cur#use-the-policy).

The parent operator retains complete `q`, `basis`, and CSM arrays in host RAM.
Workers usually start on the first forward, adjoint or normal request.
Fixed-rank Weighted CUR can start them during construction with a
[pruned rank schedule](#pruned-fft-on-rank-workers) and Packed24 storage.
By default each worker receives all sample rows of its temporal
columns, the matching spatial columns, and a subset of coil-map columns. The
number of active workers is at most `min(length(gpus), shared_rank, nCha)`.
By default, with at least two workers, the public constructor's primary worker
receives one rank column to leave room for solver storage; remaining columns
are divided among the other workers. A rank or coil count of one limits
execution to one worker even if more GPUs are listed.
Coil-map assignment also accounts for the estimated factor and primary-device
storage.

In the default partition all rank workers evaluate every coil.
For a coil whose map is owned by another worker, the map is uploaded from the
host master into a reusable single-coil buffer. Each worker still needs full
image-grid/NFFT workspaces and its factor columns, so rank distribution does not
guarantee equal memory use or that a particular reconstruction fits.
Plan capacity separately for construction and for the reconstructed image,
NFFT workspaces, solver arrays, and full-size residual or objective checks.

### Cross-rank terms and communication

For one coil, write $A_c = \sum_g A_{c,g}$, where each worker evaluates its
rank columns. The weighted normal is

$$
A^H W^H W A x
= \sum_c \sum_g A_{c,g}^H W^H W
  \left(\sum_h A_{c,h}x\right).
$$

For each sample batch and coil, participating workers download their partial
forward signals. The host sums them and broadcasts the complete signal back
to those workers. Each worker applies `abs2.(weights)` and its local adjoint. After
all batches and coils, partial images are summed on the host and copied to the
primary GPU. This order retains every cross-rank term. Summing independent
per-rank normal products would omit those terms and compute a different
operator.

Compared with channel distribution, rank distribution adds sample-domain
reduction and broadcast for each batch and coil. It uses host buffers and does
not require GPU peer access. Lower factor storage per GPU is accompanied by
additional communication; runtime depends on the actual problem and hardware.

### Sample batching and memory

`normal_sample_batch_size::Int=12_000_000` is a positive upper bound on samples
per NFFT batch in rank mode. The effective batch is
`min(nSam * nDyn, normal_sample_batch_size)`. Rows follow the flattened
sample-then-dynamic order; a batch may span readouts, and the final batch may be
shorter if the active NFFT backend supports changing the plan's output length.
All samples and factor columns are evaluated.

Smaller batches reduce sample-vector and NFFT node/interpolation storage. NFFT
nodes are updated as batches change, and more batches require more transforms
and transfers. Each worker's temporal factor still contains all sample rows for
its rank columns; spatial factors, coil maps, full image grids, solver vectors,
host factor masters, and complete input/output data are not bounded by this
keyword. It does not bound rSVD setup or constructor phase-folding buffers and
is unused by `:single`, `:channel`, and `:readout`, although the constructor
always requires a positive value.

With NFFT.jl 0.14.3 GPU plans, the package's current node-update path changes
the sample count but leaves the plan's declared output shape unchanged. A shorter
last batch can therefore raise `DimensionMismatch`. With this backend, use one
full batch or a batch size that divides `nSam * nDyn` exactly. The
NonuniformFFTs backend supports variable-length sample batches. If that optional package is installed in your Julia
environment, select it before creating the operator:

```julia
using HighOrderMRI, AbstractNFFTs, NonuniformFFTs
AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
```

This selection applies to subsequently created plans. It does not update an
existing operator's plans.

### Pruned FFT on rank workers

The full-batch pruned rank path accepts an optional `normal_options.schedule`.
Omitting it keeps the original partition. With multiple workers, the default
reserves space for CG by assigning one column to the primary GPU.

| Schedule | Work assignment |
|---|---|
| `:balanced` | Divide the factor columns approximately evenly. All devices process each coil. |
| `:coil_rank` | Alternate coils across pairs of workers. Workers keep extra columns to reduce the number of devices contributing to each coil. |
| `:coil_rank_compact` | Rotate boundary columns across coils to balance work with fewer copies. All workers participate in each coil. |

For each coil, every mode contributes exactly once. The workers sum partial
signals in acquisition order before applying data weights and the adjoint.
This preserves cross-mode terms. Floating-point reduction order can change.
The schedule leaves the factors and their rank unchanged.

With five workers, 32 coils and rank 31, `:coil_rank` assigns columns 1–6
to the primary worker. One worker in each of two pairs handles the rest
of each coil. The two pairs store columns 7–19 and 19–31 respectively.
They alternate which pair evaluates column 19. This uses 58 resident
columns across the devices and three devices per coil. With
`:coil_rank_compact`, the same work uses 34 resident columns and all five
devices per coil. Both schedules give the primary worker 192 coil–mode
pairs and each other worker 200.

To enable joint execution, uncomment `schedule=:coil_rank` in the example
below. Rebuild the PTX if it lacks the fused rank kernels.
Use `:coil_rank_compact` when memory limits the number of resident columns.
With only one or two workers the schedules can reduce to a rank split.

With enough memory, set `normal_sample_batch_size=nSam*nDyn` to process every
ADC of a coil in one batch. Each mode then needs one forward and one adjoint
FFT per coil in a normal product. This setting also works with the standard
rank path.

For 3D Float32 shared factors, the optional NonuniformFFTs 0.9.6 CUDA path can
reuse the worker's FFT grid, fuse the masked image operations with padding and
cropping, and share one interpolation table between both directions. Build the
[native resources](/reference/highorderlowrankop#experimental-pruned-fft-combination)
and select the backend after loading HighOrderMRI. For an existing W-CUR
problem with at least two visible GPUs and an image `x` on GPU 0, use

```julia
using HighOrderMRI, CUDA, AbstractNFFTs, NonuniformFFTs
AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())

resources = "/path/to/resources"
op = HighOrderLowRankOp(grid, kspha, times; fieldmap, csm, mask,
    arrayType=CuArray, gpus=[0, 1], method=:direct_shared, strategy=:global,
    policy=:weighted_cur, epsilon_H=0.01, adaptive_options=(; spatial_storage=:packed24),
    normal_distribution=:rank, normal_method=:standard,
    normal_sample_batch_size=size(kspha, 2)*size(kspha, 3),
    normal_options=(fft=:vkfft_pruned,
        # schedule=:coil_rank,
        native_ptx=joinpath(resources, "highorder_native.ptx"),
        vkfft_library=joinpath(resources, "libhighorder_vkfft.so")))
signal = try
    op * vec(x)
finally
    close(op)
end
```

The point table covers the original ADC order and a fixed grid. Changing
the nodes between batches would invalidate it. For smaller batches, omit
`normal_options`. Each worker needs about 80 bytes per ADC and 12 bytes per
masked voxel for the tables, plus tile indices, temporary storage, the
NUFFT plan and the usual rank buffers. Check each device separately.

With a schedule and `adaptive_options.spatial_storage=:packed24`, Weighted CUR
can transfer several projection tiles at once. Each GPU holds its share of
the spatial features and alternates two buffers to overlap projection with
transfers to pinned host memory. If the buffers exceed the host or device
budget, or pinned memory runs out, transfers proceed tile by tile. Check
`joint_basis_report[].deployment.spatial.assembly` for `:host_segments` or
`:host_tiled`. Both paths preserve the 32-voxel scale groups.

For the same configuration with `adaptive_options.fixed_rank`, the constructor
can prepare FFT plans and interpolation tables while building the factors.
It starts the workers after the basis passes its audit. Setup waits until
first use if you set `adaptive_options.max_memory_bytes` or any participating
GPU has less than twice the estimated plan workspace free. Close the parent
even if you never apply it.

Each explicit schedule prepares a transfer window of up to four coils in
parallel with worker setup. As each slot becomes available, the worker
prefetches the next coil map into that slot. The forward pass restores
acquisition order before summing contributions from all ranks of a coil.
Each worker caches the normal weights once and applies them in the ADC
reordering step before backprojection. A bare adjoint remains unweighted.

For CGNR with `NoNormalization()`, [`recon_HOOp`](/reference/recon-hoop)
accepts a host data matrix and raw sample weights. The same transfer window
streams the measurements for the weighted right-hand side. This avoids a
second full data matrix on the host. The wrapper computes `abs2` on the
host for either input location so the same raw weights bind identically.
Release the backend before changing weights. The primary GPU reuses its
masked image buffer for input and output. With a zero start and scalar L2
regularization, [CGNR](/reference/recon-hoop#solver-and-storage-choices)
can also keep its solver vectors inside the mask.

For window width $b$, $N_v$ masked voxels, $N_t$ samples per coil and
$s_g$ active slots on worker $g$, the pinned host buffers occupy
$8[b N_v + (b + \sum_g s_g)N_t]$ bytes. Each worker also stores $s_g$
coil and sample vector pairs. Check space for the primary solver and
replicated columns before selecting a schedule. The builder memory budget
does not limit these allocations. Close the parent operator to free them.

### Minimal rank example

This small synthetic example demonstrates construction, sample batching, and
reconstruction using only the package's default NFFT backend. Run it from the
repository project with two visible GPUs and at least three Julia threads.
It is a usage example, not an accuracy or performance benchmark.

```julia
using HighOrderMRI, CUDA, RegularizedLeastSquares

T = Float32
grid = Grid(8, 8, 1, T(1e-3), T(1e-3), T(5e-3))
nSam, nDyn, nCha = 32, 3, 2
times = repeat(reshape(collect(range(zero(T), T(3e-3); length=nSam)), :, 1), 1, nDyn)
kspha = zeros(T, 9, nSam, nDyn)
for i in 1:nDyn
    kspha[2, :, i] .= range(T(-200), T(200); length=nSam)
    kspha[3, :, i] .= T(40 * (i - 2))
end
fieldmap = reshape(collect(range(T(-30), T(30); length=64)), 8, 8)
csm = ones(Complex{T}, 8, 8, nCha)
mask = trues(8, 8)

CUDA.device!(0)
op = HighOrderLowRankOp(grid, kspha, times;
    fieldmap, csm, mask,
    arrayType=CuArray,
    gpus=[0, 1],
    method=:incremental_shared,
    method=:incremental_shared,
    L_rank=4,
    rsvd_oversample=2,
    rsvd_backend=:kernel,
    rsvd_finalize=:gram,
    rsvd_distribution=:voxel,
    normal_distribution=:rank,
    normal_sample_batch_size=32,
    shared_noadd_check=false,
)
image = try
    x = CUDA.ones(Complex{T}, prod(grid.matrixSize))
    data = CuArray(reshape(op * x, nSam * nDyn, nCha))
    weights = CUDA.ones(Complex{T}, nSam * nDyn)
    rec_params = Dict{Symbol,Any}(
        :reconSize => grid.matrixSize,
        :solver => CGNR,
        :reg => L2Regularization(1f-6),
        :iterations => 3,
    )
    recon_HOOp(op, data, weights, rec_params)  # CPU Array
finally
    close(op)
end
```

The batch size 32 splits 96 sample/dynamic points into three equal batches and
avoids the default backend's output-shape limitation. Choose a batch size for
your problem's memory and transfer costs. Replace the synthetic inputs and
solver settings for real data. To enable the optional setup check, change only
`shared_noadd_check=true`; its default remains false.

## Iterative reconstruction: readout-distributed normal operator

For independent factors, select `method=:per_readout` and
`normal_distribution=:readout`. Each worker evaluates all coils for its
contiguous readout range. Image contributions are summed, retaining all
cross-rank terms within each readout. This evaluates the same weighted normal
as channel distribution for the same independent factors, up to summation order.

With `per_readout_storage=:cpu`, each assigned spatial block is streamed once
across the worker group per normal application. Channel distribution streams
the bank on every worker. Readout distribution stores all coil maps on each GPU
and uses at most one worker per readout. `:regenerate` replaces uncached factor
transfers with generation on demand. It remains a per-readout representation;
`:readout` is not available with the shared layout.

## Resource lifecycle

`recon_HOOp` accepts raw sample weights, typically square-root density weights,
and forms the corresponding weighted encoding. The normal term is
$A^H W^H W A$. When calling `normalOperator(op, D)` directly, `D` must already
contain the real, nonnegative diagonal of $W^H W$. Low-rank distributed modes
require identical sample weights for every coil.

`recon_HOOp` releases the low-rank owned backend in a `finally` block by
default, including on a reconstruction exception. With
`recon_HOOp(...; release_backend=false)`, the backend remains available for reuse
with the same operator and weights. After direct forward or adjoint use in
rank mode or with local coil storage, or after direct normal use, release
resources explicitly.

```julia
close(op)
# To release only the owned execution backend:
release_highorder_normal_backend!(op)
```

The release stops workers and releases their device arrays and plans. Host
factor masters remain with rank and local coil operators; dropping the operator and other
references makes those arrays eligible for garbage collection. A later use of
the parent operator recreates its backend lazily. For distributed modes and
batched `:single` execution, release the backend before requesting a normal
with different weights, and create a fresh normal view after release. Closing
a derived low-rank normal view alone does not release the parent's backend.
Standard `:single` execution has no such owned backend.

For independent factors, `close(op)` also closes the source streaming or
regeneration queue. Resident explicit operators require their own explicit
`close(op)` after their final use. Operators and their derived normals share
mutable workspaces and must not be applied concurrently.

Before replacing a large operator, release it and remove references before
starting the next construction:

```julia
close(op)
op = nothing
GC.gc()
```

`@rebuild_HOOp` performs this replacement sequence. CUDA.jl maintains reusable
memory pools, so releasing live arrays does not necessarily reduce the reserved
memory reported by `nvidia-smi` immediately.

## Implementation sources

- [Constructor defaults and execution restrictions](https://github.com/BennyZhang-Codes/HighOrderMRI.jl/blob/6f056503645309e33ed77b6b849dd534c9d58c12/src/EncodingOperator/HighOrderLowRankOp.jl).
- [Rank partitioning, batching, host communication, and cleanup](https://github.com/BennyZhang-Codes/HighOrderMRI.jl/blob/6f056503645309e33ed77b6b849dd534c9d58c12/src/EncodingOperator/LowRank/rank_sharded_shared.jl).
- [Channel/readout evaluation and normal ownership](https://github.com/BennyZhang-Codes/HighOrderMRI.jl/blob/6f056503645309e33ed77b6b849dd534c9d58c12/src/EncodingOperator/LowRank/multi_gpu_normal_operator.jl).
- [FP64 no-add check and guarded fallback](https://github.com/BennyZhang-Codes/HighOrderMRI.jl/blob/6f056503645309e33ed77b6b849dd534c9d58c12/src/EncodingOperator/LowRank/distributed_shared_spatial_basis.jl).

See [Low-rank shared subspace](/theory/low-rank) and
[References and source notes](/references) for the approximation algorithms
and their scientific background.
