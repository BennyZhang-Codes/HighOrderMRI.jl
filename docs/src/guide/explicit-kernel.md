# Explicit: Direct kernel {#explicit-kernel}

The Direct kernel sums voxel contributions as it evaluates the phase.
It stores no sample-by-voxel phase matrix. In a normal product the forward
and adjoint passes each evaluate the phase. [GEMM and phase-reuse](/guide/explicit-gemm)
uses the same phase block for both passes.

Select CUDA acceleration with `implementation=:kernel`. The Direct kernel
can keep the solver vectors on the host or on the GPU. This changes when
the operator transfers data, while the encoding model stays the same.

## Host-vector execution

```julia
using CUDA

reference_op = HighOrderExplicitOp(
    grid,
    kspha,
    times;
    fieldmap,
    csm,
    mask,
    implementation=:kernel,
    arrayType=CuArray,
    gpus=[0, 1],
)
```

With the default `backend=:legacy`, masked voxels are divided into approximately equal contiguous ranges. Each GPU evaluates a partial forward signal; these partial signals are summed on the host. For the adjoint, disjoint voxel results are gathered into their original masked positions. Resident backends instead partition samples across GPUs, as described below. Both decompositions preserve the explicit phase model.

In this mode, solver vectors remain on the CPU. Each operator application
transfers its inputs to the GPU workspaces and gathers the result back to the
CPU. The encoding calculation runs in CUDA kernels. This remains the default
CUDA backend; choosing the unified entry does not enable GPU residency.

For a controlled comparison with another implementation, the grid, mask, field coefficients, coil maps, normalization, and reconstruction settings should be identical.

With `implementation=:kernel`, `kspha_dt` requires `backend=:legacy`.
The derivative forward product uses the CPU Array implementation and
`nBlock` controls its temporary phase blocks. The adjoint still uses the
ordinary CUDA encoding kernel. Both directions ignore `concomitant`
in derivative mode. For a derivative forward calculation on CUDA, choose
[`implementation=:array, arrayType=CuArray`](/guide/explicit-array).

The legacy Float64 adjoint can exceed its fixed CUDA launch register budget.
The resident direct backend caps Float64 adjoints at 128 threads per block.


## GPU-resident direct summation {#resident-direct-evaluation}

```julia
op = HighOrderExplicitOp(grid, kspha, times;
    implementation=:kernel, backend=:direct,
    fieldmap, csm, mask, gpus=[0],
)
```

`backend=:direct` evaluates the explicit forward and adjoint with resident
CUDA kernels. CG vectors remain on the primary GPU. With multiple GPUs,
the workers [split the samples](/guide/multi-gpu#resident-explicit-encoding-sample-decomposition)
and exchange images and signals through host buffers. For matrix products
that reuse a phase block, select [GEMM and phase-reuse](/guide/explicit-gemm).

Call `close(op)` after the final CUDA-operator use. Weighting and resource
ownership follow the common Explicit interface. See the [kernel API](/reference/explicit-cuda).
