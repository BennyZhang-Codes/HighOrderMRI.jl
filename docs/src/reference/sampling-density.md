# `samplingDensity`

This helper estimates a density compensation function (DCF) from a first-order
trajectory and returns its square root. Supply finite coordinates in
dimension-by-sample order, with at least one nonzero entry. The estimate
ignores coil sensitivities, off-resonance and higher-order fields.

## Example

This spiral has physical coordinates in cycles/m and unequal voxel spacings
in metres. Convert each axis to cycles per voxel before estimating density.

```julia
using HighOrderMRI, Statistics

grid = Grid(8, 8, 1, 1e-3, 1.2e-3, 5e-3)
angle_rad = range(0, 5π; length=37)
radius = range(10.0, 400.0; length=37)  # cycles/m
kx = radius .* cos.(angle_rad)
ky = radius .* sin.(angle_rad)
trajectory = permutedims(hcat(kx .* grid.Δx, ky .* grid.Δy))
shape = (grid.nX, grid.nY)
weights = samplingDensity(trajectory, shape)
normalized = samplingDensity(trajectory, shape; normalize=true)
mean_density = mean(abs2, weights)
@assert length(weights) == size(trajectory, 2)
@assert normalized ≈ weights ./ sqrt(mean_density)
@assert mean(abs2, normalized) ≈ 1
```

## Coordinate and weight scaling

The helper always divides the coordinates by `2 * maximum(abs, trajectory)`.
The axis conversion above preserves the relative scaling of the two axes
through this step. If the largest absolute node is below 0.5 cycles per voxel,
this step expands the trajectory used to estimate the DCF. Check this effect
for partial coverage. Keep the original physical coefficients in `kspha`
for the encoding operator.

The keyword `normalize` controls the **output weights** only. With
`normalize=true`, the weighted data term is divided by `mean_density`.
To preserve the minimizer with scalar L2 regularization and
`NoNormalization()`, divide the original regularization coefficient by
`mean_density` too. This rescaling leaves the relative sample weights intact.
Pass either vector once with unweighted data to
[`recon_HOOp`](/reference/recon-hoop). See
[density weighting](/guide/reconstruction#density-weighting) for the
distinction between sample and normal weights.

## API

<!--@include: ../../.generated/api/sampling-density.md-->
