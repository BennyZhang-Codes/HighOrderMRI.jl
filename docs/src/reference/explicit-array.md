# Explicit: Array options

Select `implementation=:array` with [`HighOrderExplicitOp`](/reference/highorderexplicitop).

Use the explicit CPU path to inspect a small encoding problem before choosing
low-rank approximation or GPU storage. It evaluates the physical phase directly;
its ordinary adjoint is a backprojection, not an inverse. See the
[encoding model](/theory/encoding-model) for units, normalization and mask support.

## Example

```julia
using HighOrderMRI

grid = Grid(8, 8, 1, 1e-3, 1e-3, 5e-3)
kspha = zeros(Float64, 9, 32)
kspha[2, :] .= range(-200.0, 200.0; length=32)
times = collect(range(0.0, 3e-3; length=32))
op = HighOrderExplicitOp(grid, kspha, times; arrayType=Array, nBlock=4)
x = ones(ComplexF64, prod(grid.matrixSize))
y = op * x
backprojection = reshape(adjoint(op) * y, grid.matrixSize)
@assert size(op) == (32, 64)
```

## Current boundaries

When `kspha_dt` is supplied, only the forward action becomes a derivative
product. Supply `kspha_dt` with the same shape and precision as `kspha`.
The adjoint remains the ordinary encoding adjoint and both actions ignore
`concomitant`. Avoid adjoint-based solves and normal products in this mode.
The CUDA array helpers can downcast Float64 input vectors internally.
Use the CPU path for an independently checked Float64 reference.

For the [Array block layout](/guide/explicit-array), `nBlock` must be
positive. Any remainder forms a separate final block.

## Keyword defaults

These keywords are forwarded by `HighOrderExplicitOp` for this implementation.

| Keyword | Default |
|:--|:--|
| `fieldmap` | `zeros(T, grid.matrixSize...)` |
| `csm` | `ones(Complex{T}, grid.matrixSize..., 1)` |
| `mask` | `trues(grid.matrixSize...)` |
| `concomitant` | `nothing` |
| `recon_terms` | `nothing` |
| `k_nominal` | `kspha[2:4, :]` |
| `kspha_dt` | `nothing` |
| `nBlock` | `50` |
| `arrayType` | `CuArray` |
| `verbose` | `false` |
