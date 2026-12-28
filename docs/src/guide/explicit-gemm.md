# Explicit: GEMM and phase-reuse {#explicit-gemm-and-phase-reuse}

**GEMM** means **General Matrix–Matrix Multiplication**. For compatible
matrices $A$, $B$, $C$ and scalars $\alpha$, $\beta$, it performs the update

$$
C \leftarrow \alpha\,\operatorname{op}(A)\operatorname{op}(B)+\beta C.
$$

Here `op` can leave a matrix unchanged, transpose it, or take its conjugate
transpose. The GEMM implementation constructs a complex encoding-phase
block $P_b$ and uses cuBLAS by default for its matrix products. Custom CUDA
kernels handle the complex exponential, masks and coil reduction.

Bianchi and Pruessmann describe two ways to handle the phase matrix in
non-Fourier SENSE. One stores the full matrix on the GPU. The other
generates blocks of sample rows as needed. [[24]](/references#ref-24)

HighOrderMRI supports both storage strategies in its GEMM backends.
A forward call uses matrix multiplication. A normal operator call reuses
the same phase block for the forward and adjoint products across all coils.
The [direct kernel](/guide/explicit-kernel) sums voxel contributions as it
evaluates the phase.

Use `HighOrderExplicitOp(...; implementation=:kernel)` with `backend=:blocked`, `:cached`, or `:cached_full`. `gpus=[id]` selects one GPU and multiple IDs select the internal multi-GPU implementation. The default remains `backend=:legacy`; choose a resident backend explicitly.

```julia
using CUDA

CUDA.math_mode!(CUDA.PEDANTIC_MATH)
op = HighOrderExplicitOp(grid, kspha, times;
    implementation=:kernel,
    fieldmap, csm, mask,
    gpus=[0, 1],
    backend=:blocked,
    phase_backend=:gemm,
    gemm_backend=:cublas,
    block_size=1024,
    phase_cache_bytes=0,
)
image = try
    recon_HOOp(op, CuArray(ComplexF32.(data_matrix)),
        CuArray(ComplexF32.(weight_vector)), rec_params)
finally
    close(op)
end
```

The example uses Float32 model inputs and ComplexF32 data and weights.
For Float64 inputs, use ComplexF64 data and weights. Construct the model
from host arrays and place the solver inputs on the first selected GPU.
Multi-GPU products use host buffers to exchange images and signals.
`recon_HOOp` returns a CPU image. Device IDs are zero-based and relative
to `CUDA_VISIBLE_DEVICES` when the visible list is filtered.

## Phase reuse and caching

`block_size` counts sample rows. The `nBlock` option controls the number
of blocks for Array and the legacy derivative forward product. A blocked
normal generates each uncached complex phase block once and reuses it for
the forward and adjoint products across all coils. Both `:cached` and
`:cached_full` initialize the complete phase matrix in blocks. The former
applies the matrix in blocks, the latter in one GEMM per direction on
each device.

For ComplexF32, the full complex matrix requires $8 N N_v$ bytes for $N$
stacked samples and $N_v$ masked voxels. On each GPU, count only its local
sample rows and add phase scratch, coil maps, coil images, data, solver and
library workspaces. Include cache initialization and all required transfers
in complete reconstruction timing.

With `backend=:blocked`, `phase_cache_bytes` limits a cached prefix on each GPU separately; zero is the default. The budget counts only complex phase entries and rounds down to complete sample blocks. Remaining samples are regenerated. It does not reduce the problem or approximate the phase, and excludes other workspaces. Tune the budget and block size together on the complete problem.

## Weighting and resource lifetime

`explicit_gpu_normal(op; weights)` applies `abs2` once to the raw weights.
`normalOperator(op, D)` accepts the diagonal of $W^H W$.
`normalOperator(W ∘ op)` supplies that diagonal automatically for a
`WeightingOp` named `W`. Regularization remains in the solver.
See the [API](/reference/explicit-cuda#weighted-normal).

Operators and their normals share mutable workspaces. Use them sequentially and call `close(op)` after the final use, including after `recon_HOOp`. For multi-GPU sample partitioning, see [Multi-GPU execution](/guide/multi-gpu#resident-explicit-encoding-sample-decomposition).


## Phase generation and normal reuse

For sample $j$ of readout $i$ in block $b$, the row of $P_b$ contains
$\exp(2\pi\mathrm{i}\Phi_i(\mathbf r_v,t_{ji}))$ for each masked voxel $v$.
Here $\Phi_i$ is the [total phase in cycles](/theory/encoding-model#signal-model).
`phase_backend=:gemm` uses a
real GEMM for the dynamic field/basis product, then adds the static off-resonance phase and
evaluates the complex exponential. `phase_backend=:kernel` evaluates that
phase sum in a CUDA kernel. Both produce the same explicit representation.

For coil images $Z_{vc}=m_v C_{vc}$, a normal application evaluates
$Y=P_bZ$. It multiplies each entry by its diagonal weight from $W^H W$
and accumulates $P_b^H Y$ using the same block. After the last block,
the kernel multiplies each coil by its conjugated sensitivity, sums the
coils and divides by $N_v$. `gemm_backend=:cublas`
uses native cuBLAS for the matrix products. This is phase reuse within an
explicit normal. Separate forward and adjoint calls regenerate the phase
blocks unless you cache them. A cache also allows reuse across CG iterations.

A partial cache keeps only complete blocks of a prefix; a full cache stores
all samples. The array dimensionality alone does not establish feasibility.
For ComplexF64 the complex phase storage doubles relative to ComplexF32.
Include setup, phase generation, cache initialization, RHS, solver and all
required transfers when comparing complete reconstruction costs.
