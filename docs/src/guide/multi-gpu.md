<script setup>
import MultiGPUFigure from '../.vitepress/theme/MultiGPUFigure.vue'
import CoilRankFigure from '../.vitepress/theme/CoilRankFigure.vue'
</script>

# Multi-GPU execution

HighOrderMRI.jl can distribute operator construction and reconstruction over
several NVIDIA GPUs. You can divide the work differently at each stage.
Check which arrays each GPU must hold, since some data are replicated
across devices.

For `HighOrderLowRankOp`, `rsvd_distribution` applies to the local rSVD
in Per-readout and Incremental Shared. Direct Shared Global can distribute
factor projection separately. In all cases `normal_distribution` selects
how the solver applies the completed operator. The default, `:auto`, uses
one device unless you request standard execution with Pruned VkFFT on
multiple GPUs. That combination distributes both coils and modes.

Start with the [two-GPU example](#minimal-rank-example) for a small synthetic
problem. For 3D shared factors, see [Accelerated NUFFT](/guide/accelerated-nufft)
and [Memory and performance](/guide/performance) before selecting a schedule.

## Method overview

<MultiGPUFigure />

**Figure 1. Two ways to distribute the weighted normal operator for a shared basis.**
Shading marks the work of one GPU $g$ in a grid of coils (rows) and modes
(columns). With channel distribution, each coil belongs to one GPU. With rank
distribution, each participating GPU needs the complete signal $s_c$ for coil
$c$ before applying its local adjoint. Using only $s_{c,g}$ would omit the
[cross-rank terms](#cross-rank-terms-and-communication) from the other GPUs.

The [coil–rank example](#four-coil-example) combines these two layouts.
It shows which coil signals stay on one GPU and which require a host sum.

## Choose a decomposition

| Operator and stage | Selection | Distributed work and storage |
|:--|:--|:--|
| Explicit legacy encoding | `HighOrderExplicitOp(...; implementation=:kernel, backend=:legacy)` | Each worker stores the spatial rows for its assigned voxels. |
| Explicit resident encoding | `backend=:direct`, `:blocked`, `:cached`, or `:cached_full` | Each worker processes its sample range using all masked voxels and coils. |
| LowRank rSVD setup | `rsvd_distribution=:voxel` | Masked voxels during factor construction and shared-basis updates. |
| Dual Region setup | `policy=:dual_region` with `arrayType=CuArray` and `gpus` | Spatial projection tiles across devices. |
| Weighted CUR setup | `policy=:weighted_cur` with `arrayType=CuArray` and `gpus` | Temporal and spatial projection tiles across the listed devices. |
| LowRank reconstruction | `normal_distribution=:auto` | [Coil and rank scheduling](#pruned-fft-on-rank-workers) for standard multi-GPU Pruned VkFFT, otherwise `:single`. |
| LowRank reconstruction | `normal_distribution=:single` | CPU execution with `arrayType=Array`, or primary-GPU execution with `CuArray`. |
| LowRank reconstruction | `normal_distribution=:channel` | Each worker processes a subset of coils. Shared factors are replicated. Per-readout factors can also be streamed or regenerated. |
| LowRank reconstruction | `normal_distribution=:rank` | Distribute shared factor columns. Workers keep subsets of the coil maps or stream them from the host with an optional [coil and rank schedule](#pruned-fft-on-rank-workers). |
| LowRank reconstruction | `normal_distribution=:readout` | Each worker processes independent readouts. Requires `method=:per_readout`. |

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

This command makes two GPUs visible to Julia and starts three Julia threads.

```bash
CUDA_VISIBLE_DEVICES=0,1 julia --threads=3 --project=.
```

Device IDs in `gpus` are zero based and relative to `CUDA_VISIBLE_DEVICES`.
With `CUDA_VISIBLE_DEVICES=4,5`, use `gpus=[0, 1]` to select physical GPUs 4
and 5. The public low-rank constructor uses `first(gpus)` as the primary GPU,
which holds the solver vectors. It does not expose a separate `primary_gpu`
keyword.

Check that CUDA can see the selected devices before constructing the operator.

```julia
using CUDA

CUDA.functional() || error("CUDA is not functional")
collect(CUDA.devices())
```

Use distinct GPU IDs. Allow one Julia thread per active GPU and one more
for coordination. Julia schedules the worker tasks on the default thread
pool. Each worker selects its CUDA device, but has no dedicated CPU thread.
Too few threads can serialize transfers and kernel launches.

## GPU workers and scheduling

The operator determines how to divide the work. Resident Explicit and
distributed LowRank use the same worker queues to run that work. Each
active GPU has a Julia task that owns its local arrays and plans. The
coordinator sends jobs to the workers and collects their replies before
reporting an error.

| Execution path | When workers start | How work is divided |
|---|---|---|
| Legacy Explicit | Temporary tasks for each product | Masked voxels |
| Resident Explicit on multiple GPUs | During construction | Contiguous sample ranges |
| LowRank with `:channel` or `:readout` | First normal request. Local coil storage can start workers on the first forward or adjoint call. | Coils or readouts |
| LowRank with `:rank` | First product or normal request. Fixed-rank Packed24 W-CUR can start workers during construction. | Modes, optionally assigned separately for each coil |

For LowRank, `normal_distribution` selects the decomposition. Within
the [pruned rank path](#pruned-fft-on-rank-workers), `normal_options.schedule`
assigns individual coil–mode pairs. The automatic schedule is `:coil_rank`.
The [four-coil schedule](#four-coil-example) requires an explicit selection.
See [resource lifecycle](#resource-lifecycle) for reuse and cleanup.

## Legacy explicit encoding: voxel decomposition

`HighOrderExplicitOp(...; implementation=:kernel)` uses voxel decomposition
with its default `backend=:legacy`.
Each GPU retains its field-map values, basis rows, coil-map rows, and workspaces.
The host sums the partial k-space signals in the forward operation and
restores the original voxel order within the mask in the adjoint. This backend uses CPU solver
storage.

## Resident explicit encoding: sample decomposition

The following example splits the samples across two GPUs and keeps the
solver vectors on the first GPU.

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
The input image and partial output images pass through reusable host buffers.
GPU peer access is not required. Forward samples are assembled in their original
order, while adjoint and normal image contributions are summed.

`:blocked` reuses each complex phase block in both products of the weighted
normal. `:direct` evaluates the direct kernels. `:cached` and `:cached_full`
retain all local phase rows. `:cached_full` also uses a full sample-by-coil
workspace. With `:blocked`, `phase_cache_bytes` optionally retains a prefix of
complete phase blocks on each GPU. Its default is zero. The cache budget counts
complex phase entries, so include model arrays, scratch, solver storage, and
library workspaces when checking memory on every device.

Pass GPU data and weights to `recon_HOOp` for resident execution. Call `close(op)`
after the final use. The wrapper does not release resident explicit operators.
See [Choose an operator](/guide/operators) for backend settings.

## Low-rank setup: voxel-distributed rSVD

These settings split the masked voxels across two GPUs during factorization.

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
partitions its columns and the corresponding rows of the random test matrix.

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
Voxel distribution also works on a single GPU. The number of selected devices
must not exceed `count(mask)`. With `rsvd_distribution=:auto`, voxel distribution is selected for CUDA with
multiple GPUs, the kernel backend, and Gram finalization. The chunked backend
requires explicit `:voxel` selection.

The fused kernels process sketch columns in batches of at most 16. The full
sketch can span several batches, subject to the bound
`L_rank + rsvd_oversample <= min(nSam, nVox)`. `rsvd_chunk` bounds the voxel
blocks used by the chunked implementation. Reconstruction uses a separate sample batch size.

### Optional no-add check during shared-basis construction

`shared_noadd_check=false` is the default. Set it to `true` only with
voxel-distributed shared rSVD (`method=:incremental_shared`, CUDA and
Gram finalization). It is independent of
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
uses the full residual norm. It can differ from the original diagnostic, which
discards tiny residual eigenvalues. That diagnostic difference does not feed
back into factor construction. CG batching and GPU communication remain unchanged.

## Iterative reconstruction: channel-distributed normal operator

Select `normal_distribution=:channel` on a CUDA operator with at least two GPUs.
The first `min(length(gpus), nCha)` devices each evaluate a group of coils.
With shared factors each worker uses the full `q` and `basis`.
Let $\mathcal C_g$ denote the coils assigned to worker $g$ and $W_c$ the
$N\times N$ diagonal block of $W$ for coil $c$. `recon_HOOp` repeats the
same sample weights across coils. The normal product is

$$
A^H W^H W A x
= \sum_g \sum_{c\in\mathcal C_g} A_c^H W_c^H W_c A_c x.
$$

The input image is broadcast through host memory, and the workers' image
contributions are summed and returned to the primary GPU. By default the backend is created
lazily on the first normal-operator request. Once it exists, shared-basis GPU
adjoints also reuse the channel workers, including the solver's initial
right-hand side. A standalone adjoint before backend creation uses the primary
GPU.

By default, the primary worker uses views of the source operator's
storage. The parent still holds **all coil maps on the primary GPU**.
Other workers receive their assigned coil maps and a complete copy of the
shared factors. To reduce coil-map storage on the primary GPU as well,
see [local coil storage](#local-coil-storage). For independent Per-readout
factors, `:cpu` or `:regenerate` storage uses bounded GPU queues.

### Optional batched execution within each coil group

With shared 3D Float32 factors, `normal_method=:batched` processes
2, 4 or 8 coils together within a worker. The [NUFFT guide](/guide/accelerated-nufft)
covers cuFFT, Pruned VkFFT, cooperative gather and the required backend.

### Local coil storage

For large 3D problems, the complete coil maps and a separate single-transform
plan can consume much of the primary GPU's memory. Set `channel_storage=:local`
inside `normal_options` with `normal_method=:batched`,
`normal_distribution=:channel` and `fft=:vkfft_pruned`. Then
the parent keeps the shared factors, mask and coil maps on the host. Each
worker, including the primary, uploads all modes and just its assigned coil
maps. Both dense and Packed24 spatial factors are supported. Each card must
still fit the full factors, FFT workspace, interpolation tables and local data.

See the [local coil example](/guide/accelerated-nufft#coil-batches) for
the native resource options. Each worker can use a four-thread gather
with a batch of four coils.

A forward, adjoint or normal call can start the workers. A bare adjoint
applies no sample weights. The first normal call fixes the weights until the
backend is released. With CGNR and `NoNormalization()`, [`recon_HOOp`](/reference/recon-hoop)
also accepts raw data and weights on the CPU. This path requires a zero
initial image. Workers weight their own coils and sum the backprojections
on the host. The solver vectors stay on the primary GPU.

## Rank-distributed shared execution

Select `normal_distribution=:rank` when shared-factor replication is the memory
constraint. Both construction paths require `arrayType=CuArray`, at least two
unique GPU IDs and shared spatial factors. For Incremental Shared, use the following settings.

- `method=:incremental_shared` (the default)
- voxel-distributed rSVD, either explicit `:voxel` or eligible `:auto`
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
Each worker receives all sample rows of its temporal columns and the
matching spatial columns. At most `min(length(gpus), shared_rank, nCha)`
workers participate. A rank or coil count of one limits execution to one worker.

In the original `:rank` partition without a schedule, all workers evaluate
every coil. With multiple workers, the primary worker receives one rank
column to leave room for solver storage. The other workers split the remaining
columns. Each worker stores a subset of coil maps, accounting for factor
storage and the additional memory required on the primary GPU.
For a coil whose map is owned by another worker, the map is uploaded from the
host master into a reusable single-coil buffer. Each worker still needs full
image-grid/NFFT workspaces and its factor columns, so rank distribution does not
guarantee equal memory use or that a particular reconstruction fits.
Plan capacity separately for construction and for the reconstructed image,
NFFT workspaces, solver arrays, and full-size residual or objective checks.

### Cross-rank terms and communication

For each coil let $\mathcal R_{c,g}$ be the set of modes assigned to
worker $g$. With $A_{cr}$ the contribution of one mode, define

$$
A_{c,g} = \sum_{r \in \mathcal R_{c,g}} A_{cr}, \qquad
A_c = \sum_g A_{c,g}.
$$

The sets partition the modes **for each coil**. A worker can hold a
column that it uses for only some coils. With the same per-coil
weight blocks $W_c$, the [weighted normal](/theory/low-rank#weighted-normal-and-rank-execution)
is

$$
A^H W^H W A x
= \sum_c \sum_g A_{c,g}^H W_c^H W_c
  \left(\sum_h A_{c,h}x\right).
$$

When multiple workers share a coil, they download their partial forward
signals for each sample batch. The host sums them and broadcasts the complete
signal back to those workers. A worker handling every mode of a coil can
keep its signal on the device. Each worker applies the diagonal of $W_c^H W_c$ once
and then its local adjoint. After
all batches and coils, partial images are summed on the host and copied to the
primary GPU. This order retains every cross-rank term. Summing independent
per-rank normal products would omit those terms and compute a different
operator.

The reduction and broadcast for shared coils use host buffers and do not
require GPU peer access. The [schedule](#pruned-fft-on-rank-workers)
determines how many coils need these transfers and how many factor columns
each GPU stores.

### Sample batching and memory

`normal_sample_batch_size::Int=12_000_000` is a positive upper bound on samples
per NFFT batch in rank mode. The effective batch is
`min(nSam * nDyn, normal_sample_batch_size)`. Rows follow the flattened
sample-then-dynamic order. A batch may span readouts, and the final batch may be
shorter if the active NFFT backend supports changing the plan's output length.
All samples and factor columns are evaluated.

Smaller batches reduce sample-vector and NFFT node/interpolation storage. NFFT
nodes are updated as batches change, and more batches require more transforms
and transfers. Each worker's temporal factor still contains all sample rows for
its rank columns. Spatial factors, coil maps, full image grids, solver vectors,
host factor masters, and complete input/output data are not bounded by this
keyword. It does not bound rSVD setup or constructor phase-folding buffers and
is unused by `:single`, `:channel`, and `:readout`, although the constructor
always requires a positive value.

With NFFT.jl 0.14.3 GPU plans, the package's current node-update path changes
the sample count but leaves the plan's declared output shape unchanged. A shorter
last batch can therefore raise `DimensionMismatch`. With this backend, use one
full batch or a batch size that divides `nSam * nDyn` exactly. The
NonuniformFFTs backend supports variable-length sample batches. If that optional package is installed in your Julia
environment, select it before creating the operator.

```julia
using HighOrderMRI, AbstractNFFTs, NonuniformFFTs
AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
```

This selection applies to subsequently created plans. It does not update an
existing operator's plans.

### Pruned FFT on rank workers

With multiple GPUs, `normal_method=:standard` and `normal_options.fft=:vkfft_pruned`,
the default `normal_distribution=:auto` selects `:rank` and `schedule=:coil_rank`.
Supply the native resources and use one batch for all ADC samples.
The [rank worker example](/guide/accelerated-nufft#rank-workers) shows the full call.
Specifying `gpus` alone leaves the solver on one device. The CPU stages coil
maps and sums partial signals. GPU workers run the transforms and interpolation.

Set `normal_options.schedule` to choose another schedule. To keep the original
partition, specify `normal_distribution=:rank` and omit `schedule`. With multiple
workers that partition reserves space for CG by assigning one column to the primary GPU.

| Schedule | Work assignment |
|---|---|
| `:balanced` | Divide the factor columns approximately evenly. All devices process each coil. |
| `:coil_rank` | Alternate coils across pairs of workers. Workers keep extra columns to reduce the number of devices contributing to each coil. |
| `:coil_rank_compact` | Rotate boundary columns across coils to balance work with fewer copies. All workers participate in each coil. |
| `:coil_rank_batched` | Give each secondary GPU groups of four coils. Split its first group with the primary GPU and process its remaining groups locally. |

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

Rebuild older PTX files if they lack the fused rank kernels.
Use `:coil_rank_compact` when memory limits the number of resident columns.
With only one or two workers the single-coil schedules can reduce to a rank split.

### Four-coil example

Consider 32 coils, 14 modes and five GPUs. With `:balanced`, every GPU
computes part of every coil signal. The
[four-coil schedule](/guide/accelerated-nufft#four-coil-rank-workers)
gives each secondary GPU two batches of four coils. It shares the first
batch with GPU 0 and handles the second on its own.

<CoilRankFigure />

**Figure 2. Where does each coil signal travel?**
(a) Read across a row to see who computes modes 1–14 for each of four
coils. On the right, GPU 0 and GPU 1 split coils 1–4 at mode 6. GPU 1
handles all modes for coils 5–8. Blue rows stay on one GPU.
(b) For coil 5, the rank split sends five partial signals to the host
and returns the sum to all five GPUs. With four-coil batching, GPU 1
already has the complete signal. Both schedules preserve the
[cross-rank terms](#cross-rank-terms-and-communication) and sum the five
partial images on the host.

| Schedule | Coils requiring a signal sum | GPUs contributing to each such sum | Coil–mode pairs per GPU (0–4) |
|:--|--:|--:|:--|
| `:balanced` | 32 | 5 | 64, 96, 96, 96, 96 |
| `:coil_rank` | 32 | 3 | 64, 96, 96, 96, 96 |
| `:coil_rank_batched` | 16 | 2 | 92, 88, 88, 88, 92 |

All three schedules evaluate **448 coil–mode pairs** per forward or adjoint
application. For one normal product, the signal data sent to the host drop
from $32 \times 5 = 160$ to $16 \times 2 = 32$ coil vectors. The same
counts apply on the way back. This 80% reduction applies only to coil
signals. Image transfers and FFT work remain. Each secondary GPU stores
all 14 modes and uses four FFT grids, so check device memory before
selecting `:coil_rank_batched`.

### Four-coil buffers and setup

`:coil_rank_batched` requires complete groups of four and at least two
modes. It uses up to `min(length(gpus), shared_rank, nCha ÷ 4 + 1)` workers.
Each worker keeps its assigned coil maps on the device.

The four-coil transfer buffers hold two four-coil ADC blocks per secondary
GPU, one masked input image and one masked output per worker. For `p` workers,
this uses `8 * (8 * (p - 1) * nSam * nDyn + (p + 1) * nVox)` bytes of pinned
host memory. Fixed-rank Packed24 W-CUR counts buffers allocated during
construction against its host budget. With an explicit `max_memory_bytes` or
too little free memory, worker setup waits until the first operator call.
If the basis fails its audit, the constructor releases any grids and buffers
already prepared.

With `schedule=:coil_rank_batched`, each worker builds its interpolation
table in its own point order. For half-width 3 and grid dimensions divisible
by four and at least 12, the worker records the stencil offsets as it fills
the point list. Other grid sizes use the general tile lookup.

After the basis passes the audit, the primary GPU folds the phase corrections
and normalization into the host copy of `Q`. During four-coil plan preparation
it processes several columns at a time if memory permits. The temporary buffer
uses at most 256 MiB or one column, whichever is larger. A single column
suffices when the FFT plan needs the remaining space.

Workers can upload their modes and coil maps while the FFT plans finish
if each GPU has room for both. Each worker copies its contiguous block of
`Q` directly from the host matrix. Packed24 requires two transfers per mode
range, one for the packed values and one for the scales. The secondary GPUs
each copy a contiguous group of coil maps. The primary copies the first
four maps from each group separately.

With enough memory, set `normal_sample_batch_size=nSam*nDyn` to process every
ADC sample for one coil in one batch. Each mode then needs one forward and one adjoint
FFT per coil in a normal product. This setting also works with the standard
rank path.

Pruning requires the full ADC batch. The interpolation table depends on
the exact ADC order and grid. See [rank workers](/guide/accelerated-nufft#rank-workers)
for the settings and [storage estimates](/guide/performance#shared-factor-storage)
for the table and pipeline sizes.

For fixed-rank Weighted CUR with Packed24 storage and
`schedule=:coil_rank_batched`, each GPU can keep its share of the feature
matrix and output factor until projection finishes. The workers compute
the phase in tiles, then copy the completed columns into disjoint rows
of the host factor. The temporal factor uses ADC rows and the spatial
factor uses masked voxels. The builder checks the host and each GPU
separately for each factor. The two factors need not use the same transfer
path.

Inspect `joint_basis_report[].deployment.temporal.assembly` and
`joint_basis_report[].deployment.spatial.assembly` for the paths used.

| Value | Transfer to the host |
| --- | --- |
| `:host_shards` | Each worker returns its complete shard, column by column. |
| `:host_segments` | For Packed24, two pinned buffers alternate between projection and download. |
| `:host_tiled` | Each worker returns one projection tile at a time. |

When a whole shard would exceed the budget, the temporal projection falls
back to tiles. Scheduled Packed24 spatial projection can still use segments
if both buffers fit and the host can pin them. Otherwise it uses tiles.
All three paths keep the same 32-voxel scale groups.

For scheduled, fixed-rank Packed24 W-CUR, the constructor can prepare FFT
plans and interpolation tables during factor construction. Workers start
after the basis passes its audit. An explicit `adaptive_options.max_memory_bytes`
or insufficient memory for early setup defers worker initialization until
first use and disables whole-shard returns. Close the parent even if you
never apply it.

The single-coil schedules prepare a transfer window of up to four coils in
parallel with worker setup. As each slot becomes available, the worker
prefetches the next coil map into that slot. The forward pass restores
acquisition order before summing contributions from all ranks of a coil.
Each worker caches the normal weights once and applies them in the ADC
reordering step before backprojection. A bare adjoint remains unweighted.

For CGNR with `NoNormalization()`, [`recon_HOOp`](/reference/recon-hoop)
accepts a host data matrix and raw sample weights. The single-coil schedules
reuse the transfer window for the weighted right-hand side. The wrapper computes `abs2` on the
host whether the input weights reside on the CPU or GPU. Scheduled rank
CGNR with `NoNormalization()` requires a zero start. Release the backend
before changing weights. With a partial mask, a scalar zero start, a finite
nonnegative scalar L2 weight and at most `count(mask)` iterations,
[CGNR](/reference/recon-hoop#solver-and-storage-choices) can also keep
its solver vectors inside the mask.

### Minimal rank example

This small synthetic example demonstrates construction, sample batching, and
reconstruction using only the package's default NFFT backend. Run it from the
repository project with two visible GPUs and at least three Julia threads.
The data come from the same operator used in the solve, so the example
checks the calling sequence only.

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

A batch size of 32 processes the 96 samples in three equal batches and
avoids the default backend's output-shape limitation. Choose a batch size for
your problem's memory and transfer costs. Replace the synthetic inputs and
solver settings for real data. To enable the optional setup check, change only
`shared_noadd_check` to `true`.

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
transfers with generation on demand. The `:readout` distribution requires
independent per-readout factors.

## Resource lifecycle

`recon_HOOp` accepts raw sample weights, typically square-root density weights,
and forms the corresponding weighted encoding. The normal term is
$A^H W^H W A$. When calling `normalOperator(op, D)` directly, `D` must already
contain the real, nonnegative diagonal of $W^H W$. Distributed LowRank
modes and batched `:single` accept one block of `nSam * nDyn` entries or
the same block repeated for every coil.

`recon_HOOp` releases the low-rank owned backend in a `finally` block by
default, including on a reconstruction exception. With
`recon_HOOp(...; release_backend=false)`, the backend remains available for reuse
with the same operator and weights. After direct forward or adjoint use in
rank mode or with local coil storage, or after direct normal use, release
resources explicitly.

```julia
release_highorder_normal_backend!(op)  # Keep the parent and its source queue for reuse.
close(op)                              # After the final use, also close the queue.
```

Resident Explicit and distributed LowRank [release each shard on its GPU](/reference/resources#close)
and wait for all workers to exit before releasing shared host buffers. Rank and
local coil operators retain the complete factors on the host until all
references to those arrays are gone. A later use of
the parent operator recreates its backend lazily. For distributed modes and
batched `:single` execution, release the backend before requesting a normal
with different weights, and create a fresh normal view after release. Closing
a derived low-rank normal view alone does not release the parent's backend.
Standard `:single` execution has no such owned backend.

For independent factors, `close(op)` also closes the source streaming or
regeneration queue. Resident explicit operators require their own explicit
`close(op)` after their final use. Operators and their derived normals share
mutable workspaces and must not be applied concurrently.

To free memory before building a new operator, close the old one and drop
any remaining references to it.

```julia
close(op)
op = nothing
GC.gc()
```

`@rebuild_HOOp` performs this replacement sequence. When checking memory
after `close(op)`, distinguish active allocations from memory that CUDA.jl
reserves for reuse. Solver vectors held by the caller remain active.
Freed worker buffers can still count towards the process memory shown by
`nvidia-smi` until the pool returns that space to the driver.

## Implementation sources

See the [current source layout](/guide/operators#implementation-paths).
Both operator families use `gpu_workers.jl` for task dispatch and
`gpu_lifecycle.jl` for cleanup.
The rank schedule, transfer pipeline and shard operations live in
`LowRank/Execution/` alongside the channel and readout backends.
`LowRank/Basis/incremental_distributed.jl` contains the distributed basis update.

See the [LowRank API](/reference/highorderlowrankop) for the constructor
and [resource lifecycle](/reference/resources) for backend ownership.
