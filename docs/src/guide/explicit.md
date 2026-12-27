<script setup>
import ExplicitFigure from '../.vitepress/theme/ExplicitFigure.vue'
</script>

# Explicit reconstruction

`HighOrderExplicitOp` selects the implementation for the Explicit family.
Use Array for a CPU reference. On a GPU, choose Array, the Direct kernel
or GEMM with phase reuse.

## Method overview

<ExplicitFigure />

**Figure 1. Explicit encoding and phase reuse.**
(a) Each implementation evaluates the same [total phase](/theory/encoding-model#signal-model)
in cycles for sample $j$ of readout $i$ and masked voxel $v$. The Direct kernel evaluates
the phase again on the adjoint pass. (b) GEMM uses the same block $P_b$
for both products. Each column of $Z$ contains one coil image. Here all
coils use the same sample weights $W_b$. Starting
from $U=0$, the adjoint adds each weighted block to $U$. The final division
by $N_v$ combines the two factors of $1/\sqrt{N_v}$ in the forward and
adjoint operators. The intermediate $Y_b$ is unnormalized.

## Implementations

| Implementation | Selection | Solver storage | Detail |
|:--|:--|:--|:--|
| Array | `implementation=:array` | Selected by `arrayType` | [Array](/guide/explicit-array) |
| Direct kernel (host vectors) | `implementation=:kernel, backend=:legacy` | Host | [Direct kernel](/guide/explicit-kernel) |
| Direct kernel (GPU resident) | `implementation=:kernel, backend=:direct` | Primary GPU | [Direct kernel](/guide/explicit-kernel#resident-direct-evaluation) |
| GEMM and phase-reuse (blocked) | `implementation=:kernel, backend=:blocked` | Primary GPU | [Phase reuse](/guide/explicit-gemm) |
| GEMM and phase-reuse (cached) | `implementation=:kernel, backend=:cached` or `:cached_full` | Primary GPU | [Caching](/guide/explicit-gemm) |

The default is `implementation=:array, arrayType=CuArray`. For a CPU
reference pass `arrayType=Array`. CUDA acceleration requires
`implementation=:kernel` and `arrayType=CuArray`. It defaults to
`backend=:legacy`. For the three matrix backends, `phase_backend` selects
how to generate phase blocks and `gemm_backend` selects the matrix
multiplication implementation. All five backends evaluate the full selected phase.

## Readout layout

Explicit implementations accept `(nTerm,N)` coefficients and `N` times,
where `nTerm` is 9 or 16 and `N = nSam * nDyn`.
For several readouts of one image, flatten the sample/readout axes with samples
varying fastest. Flatten data in the same order, retaining coils as the final
axis. This combines all measurements without deleting samples or changing the
physical model. LowRank also accepts a separate readout axis directly.

## Common contracts

All paths use the [same physical model](/theory/encoding-model), mask and
symmetric voxel normalization. Pass one raw complex weight per sample
to `recon_HOOp`, for example a square-root density weight.
`normalOperator(op, D)` receives the real nonnegative diagonal of $W^H W$.
For Array and the legacy kernel, repeat the diagonal across coils with
`D = repeat(abs2.(weights), nCha)`. Resident backends also accept a
single block of `N` entries.

Derivative `kspha_dt` modes have a forward-only limitation described
in the Array and Direct kernel pages and must not be used for
ordinary CG normals.

Use the [Explicit API](/reference/highorderexplicitop) for the family wrapper,
the [reconstruction workflow](/guide/reconstruction) for solving, and the
[resource reference](/reference/resources) for CUDA lifecycle management.
