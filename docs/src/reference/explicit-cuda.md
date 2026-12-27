# Explicit: CUDA options

Select `implementation=:kernel` with [`HighOrderExplicitOp`](/reference/highorderexplicitop).

Use this constructor for explicit CUDA encoding. Legacy mode partitions voxels
and keeps solver vectors on the host. Resident modes partition sample rows
and keep solver vectors on the primary GPU. Read the
[operator guide](/guide/operators) for the choice of implementation.

## Backends and storage

- `:legacy` preserves the original fused kernels and CPU solver storage. Multi-GPU execution partitions masked voxels.
- `:direct` retains the direct CUDA encoding kernels with resident workspaces and GPU solver storage.
- `:blocked` generates a complex phase block, applies all coils, and reuses that block for both products of the weighted normal.
- `:cached` retains the full complex phase matrix and applies it in sample blocks.
- `:cached_full` retains the same full matrix and applies one complete GEMM per forward or adjoint; it also needs a full sample-by-coil workspace.

Both full-cache modes initialize the matrix in blocks. Let `N` be the
number of samples after stacking readouts. For `ComplexF32`, the full
matrix alone requires `8 * N * count(mask)` bytes on one GPU. Include
phase scratch, CSM, coil images, solver vectors, data and library workspaces.

For resident multi-GPU backends, each worker stores all masked voxels and
coils and evaluates a contiguous sample range. Each GPU needs at least one
sample and enough memory for its own phase blocks. The first GPU also
holds the solver vectors and complete reconstruction inputs. Legacy mode
requires at least one masked voxel per GPU.

## Partial phase caching

With `backend=:blocked`, `phase_cache_bytes` retains a prefix of complex phase blocks and regenerates the rest. The budget counts cached complex entries only, rounds down to complete blocks, and applies to each GPU independently. It excludes the other workspaces and the allocator/library reserve. A positive budget therefore does not guarantee that construction fits available memory.

The budget is explicit; the constructor does not automatically choose a cache
size from free memory. For full caching or a nonempty prefix cache, its
allocation estimate includes model, scratch, and solver allowances and must
be below `0.8 * CUDA.free_memory()` on that worker. This leaves a 20% margin
for libraries and allocator overhead, rather than an unconditional fit guarantee.

The default zero recomputes every block. Cache initialization belongs in one-shot reconstruction time. Partial caching preserves all samples, coils, mask voxels, and phase terms. It is separate from the complete-matrix `:cached` and `:cached_full` modes.

## Matrix execution

The resident matrix backends store $P_b$ as `(block_samples,nVox)`, with
entries $\exp(\mathrm{i}2\pi\Phi_i(\mathbf r_v,t_{ji}))$ for each sample
$j$ of readout $i$ in the block and each masked voxel $v$. With
`phase_backend=:gemm`, a real GEMM
evaluates the prepared dynamic coefficient/basis product; the phase kernel
adds `times * fieldmap` and evaluates the complex exponential. With
`:kernel`, that kernel also evaluates the dynamic phase sum. The default
`gemm_backend=:cublas` calls cuBLAS directly. Use `:auto` for Julia's
`mul!` dispatch.

For a normal application, `Z` contains the masked image multiplied by every
CSM. `explicit_gpu_normal!` computes `Y = P_b * Z`, applies the already
squared diagonal weights to `Y`, and accumulates `Q += P_b' * Y`. The same
`P_b` is reused for both products. Native cuBLAS uses transpose flags `N,N`
and `C,N`, so it does not allocate a conjugate-transposed copy of `P_b`.
After all blocks, the coil-reduction kernel multiplies by conjugated CSM,
sums coils, and applies `1/nVox`; scattering restores the full image shape.
Standalone forward and adjoint each apply `1/sqrt(nVox)`.

The `:direct` backend instead calls the resident direct forward and adjoint
kernels. It does not construct a phase matrix or use the matrix-block reuse
described above.

## Returns and lifecycle

The operator has `N * nCha` rows and `prod(grid.matrixSize)` columns.
Construct it with host model arrays. Resident input and output vectors
must be `CuArray`s on `first(gpus)`. Pass GPU data and weights to
`recon_HOOp` to keep CG vectors on that device. It returns a CPU image.

Operators and derived normals share mutable workspaces and are not reentrant. Call `close(op)` after their final use. The reconstruction wrapper does not automatically close resident explicit operators.

## Weighted normal

```julia
using LinearOperatorCollection

N = explicit_gpu_normal(op; weights=weights_gpu)  # raw square-root weights
D = abs2.(weights_gpu)
N_same = normalOperator(op, D)                   # already squared WᴴW
```

For resident backends, `explicit_gpu_normal` accepts one raw weight per
sample or per sample and coil. It computes `abs2` once per weight.
`nothing` means unit weights. `normalOperator(op, D)` expects the real
nonnegative diagonal of $W^H W$. Each entry must remain finite when
converted to the operator precision. For a `WeightingOp` named `W`,
`normalOperator(W ∘ op)` supplies that diagonal automatically.
Regularization remains in the solver.

## Complete resident example

This synthetic example requires one CUDA GPU. It computes a weighted normal
product, not an image reconstruction or a performance measurement.

```julia
using HighOrderMRI, CUDA

CUDA.functional() || error("CUDA is not functional")
CUDA.device!(0)
grid = Grid(8, 8, 1, 1f-3, 1f-3, 5f-3)
kspha = zeros(Float32, 9, 32)
kspha[2, :] .= range(-200f0, 200f0; length=32)
times = collect(range(0f0, 3f-3; length=32))
op = HighOrderExplicitOp(grid, kspha, times; implementation=:kernel,
    gpus=[0], backend=:blocked, block_size=16, phase_cache_bytes=0)
image = try
    x = CUDA.ones(ComplexF32, prod(grid.matrixSize))
    weights = CUDA.ones(ComplexF32, size(op, 1))
    normal = explicit_gpu_normal(op; weights)
    Array(reshape(normal * x, grid.matrixSize))
finally
    close(op)
end
```

For reconstruction, pass GPU data and weights to
[`recon_HOOp`](/reference/recon-hoop). The default legacy Float64 adjoint can
exceed its fixed CUDA launch's register budget. The resident direct Float64
cap does not apply to that legacy path. See [Direct kernel](/guide/explicit-kernel#host-vector-execution)
for the CPU fallback and adjoint limitation when using `kspha_dt`.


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
| `nBlock` | `50` (legacy derivative forward only) |
| `arrayType` | `CuArray` |
| `gpus` | `[0]` |
| `backend` | `:legacy` |
| `block_size` | `320` |
| `phase_backend` | `:kernel` |
| `gemm_backend` | `:cublas` |
| `phase_cache_bytes` | `0` |
| `forward_threads` | `256` (resident Direct kernel) |
| `adjoint_threads` | `512` (resident Direct kernel, capped at 128 for Float64) |
| `verbose` | `false` |

## Weighted normal API

<!--@include: ../../.generated/api/explicit-gpu-normal.md-->
