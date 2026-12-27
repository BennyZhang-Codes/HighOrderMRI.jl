# Reconstruction workflow

Prepare the field coefficients and coil maps, then check the encoding
operator before choosing sample weights and solving for the image.

## Complete CPU example

Start with the [complete synthetic reconstruction example](/reference/recon-hoop#example).
It checks the solution and two residuals against known values. The sections
below describe how to replace the synthetic inputs with acquisition data.

## Data layout

For LowRank, `nDyn` counts readouts of a **single image**. Do not stack
frames with different unknown images on this axis. The principal dimensions are

```julia
size(kspha) == (nTerm, nSam, nDyn)
size(times) == (nSam, nDyn)
size(data) == (nSam, nDyn, nCha)
size(weight) == (nSam, nDyn)
```

Reshape the data for `recon_HOOp` without permuting axes. If weights are
already available, flatten them in the same order.

```julia
data_matrix = reshape(data, nSam * nDyn, nCha)
weight_vector = vec(weight)
data_for_recon, csm_for_recon = data_matrix, csm
```

Samples vary fastest, followed by readouts and then receive channels.
See [Symbols and notation](/theory/symbols#implementation-array-names).

Apply axis permutations, reversals, shifts and crops consistently to all maps
and masks. Check the [coordinate frame](/theory/coordinate-systems) of the
trajectory and higher-order coefficients as well.

## Dynamic field coefficients

Each column of `kspha` describes the accumulated phase for one k-space
sample. If the field and imaging data use different time grids,
[interpolate the phase coefficients](/guide/field-preprocessing#interpolation-to-adc-times).
Express them in cycles per spatial basis unit, using the coordinates of
`Grid` and the
[solid-harmonic row order](/theory/encoding-model#solid-harmonic-basis-order).
Account for [zeroth-order phase](/guide/reconstruction-protocol#reconstruction-term-selection)
exactly once. Keep the trajectory, data and weights in the same sample order.

## Optional coil compression

When compressing coils, fit one transform and apply it to both acquired data
and coil sensitivity maps (CSM) before constructing the operator.

```julia
data_for_recon, csm_for_recon, coil_transform = compress_coils(
    data_matrix,
    csm;
    data_coil_dim=2,
    csm_coil_dim=ndims(csm),
    n_virtual_coils=10,
    noise_covariance,
)
```

Supply `noise_covariance` from compatible noise-only samples for prewhitening,
or omit the keyword for conventional global SVD compression. Prewhitening
acts across receive channels. Sample density weighting acts across ADC rows.
Reuse the fitted transform across implementations.
[Coil compression](/guide/coil-compression) covers covariance estimation,
dwell-time correction and calibration.

## Encoding operator

Construct `op` with `csm=csm_for_recon` so its receive channels match
`data_for_recon`. Use `HighOrderExplicitOp` as a numerical reference on
tractable problems. For repeated large-scale evaluations, check the
approximation of `HighOrderLowRankOp` against that reference. See
[encoding operators](/guide/operators) for construction choices and
[scientific validation](/guide/validation) for the comparisons.

## Density weighting

Use unit weights for ordinary least squares in the chosen coil basis.
For density-weighted least squares, estimate the density compensation
function (DCF) from the synchronized first-order trajectory. The following
example uses measured x and y coefficients in cycles/m and spacings in
metres. If `recon_terms` substitutes the nominal trajectory, use its
corresponding rows for a nominal DCF.

```julia
kxy = reshape(kspha[2:3, :, :], 2, :)
trajectory = kxy .* [grid.Δx, grid.Δy]  # cycles per voxel
weight_vector = samplingDensity(trajectory, (grid.nX, grid.nY))
```

The axis factors matter for unequal voxel spacings. In 3D use rows `2:4`,
all three voxel spacings and `grid.matrixSize`.
[`samplingDensity`](/reference/sampling-density#coordinate-and-weight-scaling)
then rescales all nodes by a single maximum. Keep `kspha` in physical units.

| Interface | Weight to supply |
| --- | --- |
| `recon_HOOp(op, data, w, params)` | Raw complex weights $w$, one per row, shared across coils. Use the square-root DCF returned by `samplingDensity` with unweighted data. |
| [`explicit_gpu_normal(op; weights=w)`](/reference/explicit-cuda#weighted-normal) | Raw weights for a resident explicit backend. |
| Optimized `normalOperator(op, D)` | Real nonnegative diagonal $D=W^H W$, computed as `abs2.(w)` for each sample. |
| [`global_basis_weights`](/guide/incremental-shared#optional-final-recompression) | Squared sample weights for optional basis compression only. The reconstruction still needs its own $w$. |

The optimized normal interfaces in the table include resident Explicit,
batched LowRank and distributed LowRank. The standard single-device
LowRank path delegates to LinearOperatorCollection. For that path,
use `recon_HOOp` to repeat the weights across coils or supply a weighting
operator covering **every** sample and coil when forming a normal directly.

Changing the relative weights changes the objective. A solver preconditioner
can change the convergence rate while preserving the objective. Keep the same
$w$ across encoding implementations and compare DCF choices separately.

## Solver configuration

For CGNR with only scalar L2 regularization and `NoNormalization()`,
the objective is

$$
\min_x\; \lVert W(Ax-y)\rVert_2^2 + \lambda\lVert x\rVert_2^2.
$$

The wrapper repeats $w$ across coils to form the diagonal of $W$. For
`normalize=true` in `samplingDensity`, let $m$ be the mean of
`abs2.(weight_vector)` **before** normalization. The new weights are
$w/\sqrt m$. With `NoNormalization()`, use $\lambda/m$ to preserve the
same minimizer. The example settings below illustrate the interface for a
Float32 operator. Select the regularization strength and stopping tolerance
for the data scale and noise level.

```julia
using RegularizedLeastSquares

rec_params = Dict{Symbol,Any}(
    :reconSize => (grid.nX, grid.nY),
    :reg => L2Regularization(1f-9),
    :normalizeReg => NoNormalization(),
    :relTol => 1f-5,
    :iterations => 20,
    :solver => CGNR,
)
```

For a three-dimensional reconstruction, use the full grid shape.

```julia
rec_params[:reconSize] = grid.matrixSize
```

## Reconstruction

This call uses host storage for a CPU operator or the legacy explicit CUDA
kernel. For a resident explicit or CUDA LowRank operator, follow the
[device placement rules](/reference/recon-hoop#solver-and-storage-choices).

```julia
image = recon_HOOp(
    op,
    ComplexF32.(data_for_recon),
    ComplexF32.(weight_vector),
    rec_params,
)
```

For `HighOrderLowRankOp`, [worker initialization](/reference/resources#backend-ownership-and-reuse)
depends on the backend. Fixed-rank Packed24 Weighted CUR with a pruned
rank schedule can prepare workers during construction. By default,
`recon_HOOp` releases the backend in a `finally` block after the solve.
Set `release_backend=false` only for immediate reuse of the operator and
weights. Call `close(op)` after the final use, including residual checks.
[Resident explicit operators](/guide/explicit-gemm) also require `close(op)`.

## Accuracy and convergence

Undersampling and masking can leave a nullspace in $A^H D A$. A positive
scalar $\lambda$ makes $A^H D A+\lambda I$ positive definite in exact
arithmetic. The iteration limit alone gives no measure of convergence.
Use the [CPU example](/reference/recon-hoop#checking-convergence) to
distinguish the residual of the regularized normal equations from the
weighted data misfit. A small equation residual can coexist with a large
data misfit.

When a complex reference is available, define a fixed region of interest
(ROI) with a Boolean array `roi` on the image grid. Compute NRMSE in that
region and retain the full spatial grid for SSIM.

```julia
complex_error = raw_complex_nrmse(image[roi], reference[roi])
mag_error = magnitude_nrmse(image[roi], reference[roi])
ssim = magnitude_ssim(image, reference)
```

Report the [evaluation support and alignment](/reference/image-metrics#regions-and-alignment).

## Further guidance

For LowRank, compare the [operator errors](/guide/validation#operator-level-checks)
alongside the images and [execution costs](/guide/performance).
