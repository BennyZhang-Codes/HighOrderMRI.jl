# Encoding algorithms and implementations {#encoding-operators}

Both families use the same [signal model](/theory/encoding-model). Choose
**Explicit** to evaluate the full phase directly, or **LowRank** to
combine a nonuniform FFT with an approximation of the residual modulation.

<div class="method-tree">
<div>

**[Explicit](/guide/explicit)**

`HighOrderExplicitOp`

- [Array](/guide/explicit-array) · default
- [CUDA acceleration](/reference/explicit-cuda)
  - [Direct kernel](/guide/explicit-kernel)
  - [GEMM and phase-reuse](/guide/explicit-gemm)

For a small reference problem, start with Array on the CPU. For repeated
normal products on a GPU, [GEMM can reuse phase blocks](/guide/explicit#method-overview).

</div>
<div>

**[LowRank](/guide/low-rank)**

`HighOrderLowRankOp`

- [Per-readout](/guide/per-readout)
- [Incremental Shared](/guide/incremental-shared) · default
- [Direct Shared](/guide/direct-shared)
  - [Per-readout strategy](/guide/direct-shared-per-readout)
  - [Global strategy](/guide/direct-shared-global)
    - [Default policy](/guide/direct-shared-global)
    - [Dual Region](/guide/direct-shared-global#dual-region-policy)
    - [Weighted CUR](/guide/weighted-cur)

</div>
</div>

The [Per-readout method](/guide/per-readout#method-overview) keeps separate
bases. [Incremental Shared](/theory/low-rank#method-overview) merges them
readout by readout. [Direct Shared](/theory/joint-adaptive-low-rank#method-overview)
builds one basis, even when its Per-readout strategy checks each readout
separately. [Dual Region](/guide/direct-shared-global#method-overview)
and [Weighted CUR](/theory/weighted-cur#method-overview) check both the
full mask and an ROI. [GPU scheduling](/guide/multi-gpu#method-overview)
determines how the GPUs share the work.

## Method selection {#implementations}

```julia
# kspha has size (nTerm, nSam, nDyn), times has size (nSam, nDyn).
kspha_matrix = reshape(kspha, size(kspha, 1), :)
times_vector = vec(times)
explicit = HighOrderExplicitOp(grid, kspha_matrix, times_vector;
    fieldmap, csm, mask, implementation=:array, arrayType=Array)
incremental = HighOrderLowRankOp(grid, kspha, times;
    fieldmap, csm, mask, method=:incremental_shared, arrayType=Array)
direct = HighOrderLowRankOp(grid, kspha, times;
    fieldmap, csm, mask, method=:direct_shared, strategy=:global, epsilon_H=0.01, arrayType=Array)
```

These calls assume prepared inputs. Reshaping combines the readouts
without changing ADC order. Flatten any separate `concomitant` and
`k_nominal` arrays the same way for Explicit. For self-contained CPU
examples see the [Explicit API](/reference/highorderexplicitop) and
[LowRank API](/reference/highorderlowrankop).

## Common inputs

For a grid of size `(nX,nY,nZ)`, both operators use the following conventions.

- `fieldmap` has shape `(nX,nY,nZ)` or, when `nZ == 1`, `(nX,nY)`.
- `csm` has shape `(nX,nY,nZ,nCha)` or, when `nZ == 1`, `(nX,nY,nCha)`.
- `mask` is a Boolean array with the same shape as `fieldmap`. Select at least one voxel.
- `k_nominal` contains `kx`, `ky`, `kz` in that order. For Explicit use `(3,N)` with `N = nSam * nDyn`. LowRank requires `(3,nSam,nDyn)` even when you supply a single readout.
- `recon_terms` selects the [field orders](/theory/encoding-model#selecting-field-orders). Disabling first-order error substitutes `k_nominal`, which defaults to the first-order rows of `kspha`.
- `concomitant` holds the optional integrated coefficients in the order `z²`, `x²+y²`, `xz`, `yz`. Use `(4,N)` for Explicit and `(4,nSam,nDyn)` for LowRank. LowRank also accepts `(4,nSam)` for a single readout. Express the coefficients in cycles/m² using the grid's coordinate frame and origin. See [concomitant phase](/theory/encoding-model#optional-concomitant-phase).

The operator always has `prod(grid.matrixSize)` columns. The mask excludes
background voxels from encoding. The adjoint returns a full image vector
with zeros outside the mask.

## Coil compression

For data in `(nSam,nDyn,nCha)` order, combine the sample and readout
axes as above. Fit one `CoilCompressionTransform` and apply the same
right-side transform to the data and sensitivity maps. This example
assumes at least ten receive channels.

```julia
data_matrix = reshape(data, length(times), :)
data_cc, csm_cc, transform = compress_coils(
    data_matrix,
    csm;
    data_coil_dim=2,
    n_virtual_coils=10,
    noise_covariance,
)

op = HighOrderExplicitOp(grid, kspha_matrix, times_vector;
    fieldmap, csm=csm_cc, mask, arrayType=Array)
image = recon_HOOp(op, data_cc, vec(weights), rec_params)
```

Both `HighOrderExplicitOp` and `HighOrderLowRankOp` accept `csm_cc`.
Applying the same transform to the acquired signals and coil sensitivities
preserves the signal equation. Fitting separate transforms generally breaks
this relationship.

If you have noise-only data, arrange the samples in rows and the coils in
columns. Estimate the noise covariance before fitting the transform.

```julia
noise_covariance = estimate_noise_covariance(noise_data; coil_dim=2)
```

Omitting the covariance assumes independent noise with equal variance
across coils. See [Coil compression](/guide/coil-compression) for the
whitening and compression equations.

## Array-based explicit evaluation {#highorderop-array-based-explicit-evaluation}

Use [Array](/guide/explicit-array) to evaluate a small reference on the CPU or GPU.

## Direct kernel {#highorderkernelop-explicit-cuda-evaluation}

Use [direct CUDA kernels](/guide/explicit-kernel) to sum voxel contributions without storing a phase matrix.

## GPU-resident explicit reconstruction

For repeated normal products, compare the [resident direct kernel](/guide/explicit-kernel)
with [GEMM and phase-reuse](/guide/explicit-gemm) under the same memory budget.

## Shared spatial representation {#highorderlowrankop-shared-spatial-representation}

See [Incremental Shared](/guide/incremental-shared) and
[Direct Shared](/guide/direct-shared) for their different construction paths.

### Independent per-readout factors

See [Per-readout](/guide/per-readout) for local factors, streaming and regeneration.

### Direct Shared construction {#automatic-joint-shared-basis}

See [Direct Shared](/guide/direct-shared) for both strategies and fixed-rank controls.

## Implementation paths

The two public constructors live in `src/EncodingOperator/`. Both families use
`prep_kspha.jl` to select field terms, `gpu_workers.jl` to run distributed
work and `gpu_lifecycle.jl` to [release GPU resources](/reference/resources).
`HighOrderExplicitOp.jl` loads the Array and CUDA implementations in
`Explicit/`. `HighOrderLowRankOp.jl` loads the LowRank components in the same
`HighOrderMRI` module.

| LowRank source | Responsibility |
|:--|:--|
| `phase_model.jl` | Split the Fourier and residual terms, scale the NFFT nodes and compute the grid-center phase. A single slice keeps the through-plane term in the residual. |
| `operator_setup.jl` | Check the factor layout and execution options, gather masked inputs and prepare plans and workspaces. |
| `Basis/` | Construct the residual factors and evaluate the phase approximation. Dual Region and Weighted CUR share the error calculation. Each policy selects and fits its own samples. Weighted CUR calibrates the spatial map against the rounded `ComplexF32` time factor. |
| `Factors/` | Project factors in blocks, assemble device shards, store dense or Packed24 factors and manage per-readout caches. |
| `Execution/` | Apply the forward, adjoint and weighted normal operators. The parent operator owns the distributed backend. Use `release_highorder_normal_backend!(op)` to release it or `close(op)` to also close the per-readout queue. |

The default method is `method=:incremental_shared`. With `method=:per_readout`,
each readout has independent spatial factors. With `method=:direct_shared`,
the default `strategy=:per_readout` checks readouts individually and produces
one shared basis. Setting `strategy=:global` without a `policy` keeps the
original [Global strategy](/guide/direct-shared-global).

LowRank setup folds the zeroth-order phase and mask normalization into the temporal
factor once. By default, it also applies the half-voxel phase correction on
even-sized axes. Set `nfft_center_correction=false` to omit that correction.
Restoring an already corrected factor for [rank-sharded execution](/guide/multi-gpu)
preserves these values.
The same forward and adjoint methods serve all compatible shared bases.

## Numerical consistency checks

Apply the forward, adjoint and weighted normal operators to random complex
vectors and compare the results with an independent phase reference. When
comparing reconstructions, use the same data, initial image, weights,
normalization, regularization, precision and solver. The
[validation guide](/guide/validation) describes the numerical and physical
checks. See [multi-GPU execution](/guide/multi-gpu) for device scheduling
and [resource management](/reference/resources) for cleanup.
