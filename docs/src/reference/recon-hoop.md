# `recon_HOOp`

Solve a weighted inverse problem using an already constructed operator.
The [reconstruction workflow](/guide/reconstruction) explains data preparation,
weights, regularization and GPU placement. The CPU example below checks the
solver against a known solution on a fully sampled Cartesian grid.

## Example

For a single unit-sensitivity coil, a full mask and this Cartesian grid,
$A^H A=I$. With unit weights and noiseless data $y=A x_{\mathrm{ref}}$,
scalar L2 regularization gives $x=x_{\mathrm{ref}}/(1+\lambda)$.
This makes it possible to check both the image and the residuals.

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
l2_weight = T(1e-3)
rec_params = Dict{Symbol,Any}(
    :reconSize => grid.matrixSize,
    :solver => CGNR,
    :reg => L2Regularization(l2_weight),
    :normalizeReg => NoNormalization(),
    :relTol => T(1e-12),
    :iterations => 10,
)
image = recon_HOOp(op, samples, weights, rec_params)
@assert size(image) == grid.matrixSize
@assert all(isfinite, image)

x = vec(image)
y = vec(samples)
w = repeat(weights, size(samples, 2))  # one identical block per coil
d = abs2.(w)
rhs = adjoint(op) * (d .* y)
r = op * x - y
data_residual = norm(w .* r) / norm(w .* y)
normal_residual = norm(adjoint(op) * (d .* r) + l2_weight .* x) / norm(rhs)
solution_error = raw_complex_nrmse(image, reference ./ (1 + l2_weight))
@assert isapprox(data_residual, l2_weight / (1 + l2_weight); atol=1e-10)
@assert normal_residual < 1e-10
@assert solution_error < 1e-10
```

## Checking convergence

For CGNR with scalar L2 regularization and `NoNormalization()`, define
$D=W^H W$ and $b=A^H D y$. The normal equations are

$$
(A^H D A+\lambda I)x=b.
$$

The wrapper returns only the image. The example uses the forward and adjoint
to recompute two quantities from that image.

| Quantity | Interpretation |
| --- | --- |
| `normal_residual` | Relative residual of the regularized normal equations, $\lVert A^H D(Ax-y)+\lambda x\rVert_2/\lVert b\rVert_2$. A small value indicates that the image approximately solves the chosen equations. |
| `data_residual` | Relative weighted data misfit, $\lVert W(Ax-y)\rVert_2/\lVert Wy\rVert_2$. It can remain nonzero at convergence because of regularization, noise or model mismatch. |

Here the data residual equals $\lambda/(1+\lambda)$ at the exact solution.
The assertions apply to this Float64 example. For other problems,
report absolute norms when a denominator vanishes and use the effective
regularization coefficient if the solver rescales it. Each check that applies
the operator needs compatible host or device vectors and a live operator.

In RegularizedLeastSquares 0.16.12, CGNR compares its recursively updated
normal residual norm with the initial norm times `relTol`. Iteration also
stops at the smaller of `iterations` and the number of unknowns. Recomputing
the residual from the returned image checks for accumulated roundoff.
If $b=0$, a zero image already solves these equations. Handle that case
before iterating because the solver divides by the initial residual norm.

## Solver and storage choices

Let $A$ be the encoding operator, $y$ the measured data, and $W$ the diagonal
matrix of raw sample weights repeated for each coil. The usual path passes
$WA$ and $Wy$ to the solver. The normal-only paths below form $b$ directly.
Both use the Hermitian positive semidefinite data normal $A^H W^H W A$.
Masking and undersampling can make this matrix singular. Standard CG
convergence assumptions require positive definiteness on the solved space.

For CUDA LowRank and resident explicit execution, place the data matrix and
raw weight vector on `first(gpus)` using the operator's complex precision.
With [local coil storage](/guide/multi-gpu#local-coil-storage) or a
[pruned rank schedule](/guide/multi-gpu#pruned-fft-on-rank-workers), CGNR with
`NoNormalization()` also accepts a CPU `Matrix{ComplexF32}` and raw weight
vector. Workers form $A^H W^H W y$ with the weights bound to the normal.
Supply unsquared weights and unweighted measurements in both cases.
The wrapper returns a CPU image. The legacy explicit kernel path uses
host solver vectors. See [resource ownership](/reference/resources).

CGNR starts at zero by default. For scalar L2 regularization with
`NoNormalization()`, pass a full image or its vectorization in
`recParams[:x0]`. The first step uses the residual
$A^H W^H W y - (A^H W^H W A + λI)x_0$. The input image is left unchanged.

Local coil storage with CPU data and all pruned rank schedules require
a zero start. This includes `:coil_rank` selected by `normal_distribution=:auto`.
With a schedule, CGNR can store the right-hand side and
iterates on masked voxels alone for a partial mask, a scalar zero start,
a finite nonnegative scalar L2 weight and at most `count(mask)` iterations.
The weighted normal and scalar L2 term preserve zero values outside the
mask. The wrapper restores those zeros in the returned image. Other supported
configurations keep full-grid vectors. The public operator and its normal
always retain their full image dimensions.

On the benchmark branch, `encoding_weights` supplies optional row factors
$f$ for the encoding alone. The normal uses $|w f|^2$ and the right-hand
side uses $\overline{w f}\,w$ on each data row. Pass the original measurements
unchanged, including when using `HighOrderMRI.voxel_aperture`.

## API

<!--@include: ../../.generated/api/recon-hoop.md-->
