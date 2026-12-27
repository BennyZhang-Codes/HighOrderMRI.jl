# `recon_HOOp`

Solve a weighted inverse problem using an already constructed operator.
The [reconstruction workflow](/guide/reconstruction) explains data preparation,
weights, regularization and GPU placement. A complete CPU example follows;
its synthetic full Cartesian model is a usage check, not physical validation.

## Example

```julia
using HighOrderMRI, RegularizedLeastSquares, LinearAlgebra

T = Float64
nX, nY = 8, 8
grid = Grid(nX, nY, 1, T(1e-3), T(1e-3), T(5e-3))
nSam = nX * nY
kspha = zeros(T, 9, nSam)
kspha[2, :] .= repeat(T.(-4:3) ./ (nX * grid.Δx), nY)
kspha[3, :] .= repeat(T.(-4:3) ./ (nY * grid.Δy); inner=nX)
times = zeros(T, nSam)
op = HighOrderExplicitOp(grid, kspha, times; arrayType=Array, nBlock=8)
reference = zeros(Complex{T}, grid.matrixSize)
reference[3:6, 3:6, 1] .= 1
samples = reshape(op * vec(reference), nSam, 1)
weights = ones(Complex{T}, nSam)  # raw sample weights
rec_params = Dict{Symbol,Any}(
    :reconSize => grid.matrixSize,
    :solver => CGNR,
    :reg => L2Regularization(T(1e-3)),
    :iterations => 10,
)
image = recon_HOOp(op, samples, weights, rec_params)
@assert size(image) == grid.matrixSize
@assert all(isfinite, image)
```

## Solver and storage choices

Let $A$ be the encoding operator, $y$ the measured data, and $W$ the diagonal
matrix of raw sample weights repeated for each coil. The solver receives
$WA$ and $Wy$, so each raw weight is applied once to predictions and once to
measurements. The corresponding data normal is $A^H W^H W A$.
That matrix is Hermitian positive semidefinite. Standard CG
convergence assumptions require positive definiteness on the solved space;
mask nullspaces and undersampling can make the data normal singular. Choose
regularization and a solver appropriate to the problem, and check convergence.
An adjoint backprojection alone does not solve this objective.

For CUDA LowRank and resident explicit execution, place the data matrix and
raw weight vector on `first(gpus)` using the operator's complex precision.
With [local coil storage](/guide/multi-gpu#local-coil-storage) or an explicit
[pruned rank schedule](/guide/multi-gpu#pruned-fft-on-rank-workers), CGNR with
`NoNormalization()` also accepts a CPU `Matrix{ComplexF32}` and raw weight
vector. Workers form $A^H W^H W y$ with the weights bound to the normal.
Supply unsquared weights and unweighted measurements in both cases.
The wrapper returns a CPU image. The legacy explicit kernel path uses
host solver vectors. See [resource ownership](/reference/resources).

With an explicit pruned rank schedule, `Matrix` or `CuMatrix` data and
`NoNormalization()`, CGNR starts at zero. The wrapper rejects a nonzero
`recParams[:x0]` for this path. CGNR can store the right-hand side and
iterates on masked voxels alone for a partial mask, a scalar zero start,
a finite nonnegative scalar L2 weight and at most `count(mask)` iterations.
The weighted normal and scalar L2 term preserve zero values outside the
mask. The wrapper restores those zeros in the returned image. Other supported
configurations keep full-grid vectors. The public operator and its normal
always retain their full image dimensions.

## API

<!--@include: ../../.generated/api/recon-hoop.md-->
