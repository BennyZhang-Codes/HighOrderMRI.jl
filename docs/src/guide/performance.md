# Memory and performance

For a single reconstruction, include operator setup when comparing run times.
If you reuse the operator, measure the cost of each additional solve.
In both cases, check peak memory use on the host and on each GPU.

## Multi-GPU execution

The choice of GPU distribution determines which arrays each GPU stores
and which intermediate results the workers must exchange.

| Stage | Distribution | Practical consequence |
| --- | --- | --- |
| Legacy explicit kernels | Masked voxels | Partial signals must be combined. |
| Resident explicit operators | Samples | Each worker evaluates its sample block. |
| Low-rank factorization by rSVD | Masked voxels | Workers split the spatial factors during setup. |
| Reconstruction by coil | Receive channels | Each worker processes data from its assigned coils. |
| Reconstruction by readout | Readouts | Each readout needs its own low-rank factors. |
| Reconstruction by rank | Shared-basis columns | For coils split across GPUs, workers combine their predicted signals before applying the adjoint. |

Select [construction and solver distributions](/guide/multi-gpu) separately.
Even when each rank shard fits, allow space on each device for data, image
vectors, NFFT plans and communication buffers.

## Explicit phase storage and fair timing

A complete `ComplexF32` phase matrix occupies `8 * N * count(mask)` bytes,
where `N = nSam * nDyn` after stacking readouts. Add coil maps, model
arrays, data, solver vectors and library workspaces. The resident
`:blocked` backend generates phase blocks. Both `:cached` and
`:cached_full` retain the entire matrix. The default kernel backend
`:legacy` sums contributions directly.

For `:blocked`, `phase_cache_bytes` limits how many of the first phase
blocks the GPU retains. Only complete blocks fit in the cache, so the
number depends on the block size. Include operator construction and cache
generation when timing a single reconstruction. Report timings with a
reused cache separately.

### Relation to the non-Fourier SENSE preprint

Full and split phase storage are related to the strategies described by Bianchi and Pruessmann [[24]](/references#ref-24). This package adapts those encoding operations with its own phase, weighting and execution conventions. It does not reproduce every part of the preprint's reconstruction workflow. Low-rank residual-phase approximation is a separate strategy.

## Low-rank acceleration

A shared representation uses $R N_c$ transforms per direction for a
single ADC batch. A normal product includes both forward and adjoint
transforms. Splitting ADCs into batches can repeat the FFT of a given
mode and coil. A batched library call can also execute several transforms
at once. Report the schedule alongside the rank.

With independent per-readout factors of rank $L$, each direction requires
$N_{\mathrm{ro}} L N_c$ transforms. Storing all spatial factors takes
$N_v N_{\mathrm{ro}} L$ complex entries. To save GPU memory, you can
stream the factors from host memory or recompute them on demand. Include
transfer or recomputation time when comparing these options.

The [LowRank reference](/reference/highorderlowrankop) distinguishes setup workspace, retained factors, NFFT plans, sample batches and solver storage. Its documented backend restrictions apply when choosing a batch size.

[Weighted CUR](/guide/weighted-cur) can distribute temporal and spatial
projection during construction. For rank distribution, the host assembles
the complete factors. When comparing fixed and adaptive ranks, report the
time spent checking candidate ranks, recovering coefficients after rounding
and independently checking the final factors.

## Shared factor storage

Let $N=N_t N_{\mathrm{ro}}$ be the number of ADC samples per coil,
$N_v$ the number of masked voxels and $R$ the final shared rank.
The following sizes in bytes count payloads and scale values only.

| Array | Size |
| --- | --- |
| ComplexF32 time factor | $8NR$ |
| Dense ComplexF32 spatial factor | $8N_vR$ |
| Packed24 spatial factor | $6N_vR + 4\lceil N_v/32\rceil R$ |
| ComplexF32 masked coil maps | $8N_v N_c$ |
| ComplexF32 sample matrix | $8N N_c$ |

Each Packed24 group covers up to 32 consecutive **masked** voxels of
one mode. It stores a real scale and two 24-bit integers per complex
value. The time factor remains ComplexF32. In a channel split each worker
needs all $R$ modes. In a rank split, use the number of **resident** columns
on that device, including any replicas required by the
[coil and rank schedule](/guide/multi-gpu#pruned-fft-on-rank-workers).
Count the complete copies in host memory separately.

The default channel split retains all coil maps on the primary device.
With [local coil storage](/guide/multi-gpu#local-coil-storage), each
worker holds just its assigned maps and the host holds the complete set.

For single-coil rank schedules, let $b=\min(4,N_c)$ be the transfer
window and $s_g$ the maximum number of coils assigned to worker $g$
in any one window. The page-locked
host buffers occupy

$$
8\left[bN_v+\left(b+\sum_g s_g\right)N\right]\ \text{bytes}.
$$

Each worker also holds $s_g$ coil and ADC vector pairs.

With [four-coil rank workers](/guide/accelerated-nufft#four-coil-rank-workers),
each secondary GPU stores all $R$ columns of both factors. The primary GPU
stores the columns it needs for the shared groups. Allow for four FFT grids
per GPU, resident coil maps and pinned host buffers.
When the forward operator writes to a GPU array, it first assembles the
signal in a temporary host vector of `8 * nSam * nDyn * nCha` bytes.
The normal product does not allocate this vector.

Each sample contributes one ADC–tile pair for every output tile its
interpolation stencil touches. For $P$ pairs, each GPU caches $12P$
`Float32` coefficients ($48P$ bytes). The table must fit
`coefficient_cache_bytes` and its coefficient count must fit in `Int32`
even if the GPU has memory to spare.

Account for the
[interpolation tables](/guide/accelerated-nufft#rank-workers), FFT plans,
solver vectors and any separate image or data copies. A successful
construction budget check does not ensure that a complete solve fits.
Computing a full residual after the solve can produce a separate memory peak.

## Backend and precision tradeoffs

Record element types, NFFT backend, rSVD finalization and effective CUDA math
mode. Forming the Gram matrix squares the condition number of the projected
matrix. An FP64 eigendecomposition cannot recover directions already lost
when accumulating the Gram matrix at lower precision. The finalization
method can affect workspace, communication and numerical error.
See [low-rank principles](/theory/low-rank).

## Setup cost and amortization

Measure construction, forward, adjoint, normal, solver and complete reconstruction separately. When an operator is reused, an approximate break-even application count is

$$
N_{\mathrm{break}}\approx\frac{T_{\mathrm{setup}}}{T_{\mathrm{ref}}-T_{\mathrm{lr}}},
$$

provided the denominator is positive and the setup cost is the additional cost relative to the chosen reference. Define the application being counted and include necessary transfers in both timings.

## Timing a single reconstruction

Start the clock before basis construction and stop it when the solver
returns the image. With disjoint timing intervals, report

$$
T_{\mathrm{recon}} =
T_{\mathrm{basis}}+T_{\mathrm{setup}}+T_{\mathrm{RHS}}+T_{\mathrm{CG}} .
$$

| Interval | Work to include |
| --- | --- |
| Basis | Sampling, fitting, attempted ranks, final projection, packing and audit. Explicit has no low-rank basis. |
| Setup | Execution plans, worker startup, phase caches and device transfers outside the other intervals. |
| RHS | Formation of $A^H W^H W y$ and any transfers it requires. |
| CG | Iterations through the final image, including communication and reductions. |

With a [pruned rank schedule](/guide/multi-gpu#pruned-fft-on-rank-workers),
fixed-rank Weighted CUR with Packed24 storage can prepare worker plans while
building factors. Time the overlapped interval **once**. If the execution
path only exposes constructor and solver times, report those two wall times
and their combined interval. Leave unobserved subdivisions blank.

Report compilation, file I/O, preprocessing, post-solve diagnostics and
cleanup separately when measurable. If the wrapper includes cleanup in
its return time, say so. For device memory, record the primary peak,
each worker peak and the maximum simultaneous sum across GPUs. Adding
peaks reached at different times overstates simultaneous use. Record
peak host RSS separately.

## Accuracy-matched timing

Keep the measurements, geometry, mask, coil maps, weights, regularization
and stopping rule fixed. Compare run time and peak memory at similar levels
of approximation error. If the errors differ substantially, show how run
time varies with error.

Warm up compilation separately and synchronize every participating GPU around elapsed-time measurements. Repeat complete trials and report their spread. Do not add overlapping worker, transfer and device timings as though they were sequential wall time. Distinguish live allocations from memory reserved by the allocator.

Record the code revision, package environment, Julia, Python and CUDA
versions where applicable, GPU models, problem dimensions, precision,
random seed and execution parameters. For whole-brain reconstruction,
benchmark a representative acquisition with the intended matrix size,
readout length and coil count. See the [validation guide](/guide/validation)
for ways to compare reconstruction accuracy.
