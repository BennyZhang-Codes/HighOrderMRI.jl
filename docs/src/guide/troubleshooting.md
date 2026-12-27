# Troubleshooting

## Check the MRI inputs

| Observation | First check |
| --- | --- |
| An off-centre point shifts or reflects | Evaluate the [linear phase](/theory/coordinate-systems) at its physical position. Check axis directions, voxel spacing and the phase from translation. |
| A discrepancy appears only on even grids | Compare a direct Fourier sum with the [NFFT centre correction](/theory/encoding-model#nfft-sign-and-centring) applied once. |
| EPI lines or shots disagree | Check [ADC times and delays](/guide/field-preprocessing), including interline gaps, alternating sample order and the units of the stored delay. |
| Field correction increases blur | Check the sign and units of the field map, its time origin, and whether the supplied coefficients already include the [concomitant terms](/theory/encoding-model#optional-concomitant-phase). |
| A direct normal product differs from the solver's | Check the [values and length of the weights](/guide/reconstruction#density-weighting). `recon_HOOp` and `explicit_gpu_normal` take raw multipliers. Optimized normals use squared magnitudes. A standard single-device LowRank normal needs weights covering all coils. |
| Weighted CUR meets its tolerance but a local image difference persists | Inspect [endpoint and tail errors](/guide/weighted-cur#interpret-the-report), then compare [encoding products and convergence](/guide/validation#operator-level-checks) on the same input. |

## Check the active environment

Start Julia with the intended project and record `VERSION` and `Pkg.status()`. The package loads plotting dependencies even for reconstruction use. For a headless session set `MPLBACKEND=Agg` before starting Julia.

```julia
using Pkg, PyCall
Pkg.status()
println((python=PyCall.python, version=PyCall.pyversion, library=PyCall.libpython))
```

The Julia Manifest does not by itself identify the external Python executable and shared library selected by PyCall. If a Python change is needed, use an isolated Julia depot, select the interpreter explicitly, rebuild PyCall there, and restart Julia. A package version combination from one machine is not a universal compatibility guarantee.

## Check GPU availability and placement

```julia
using CUDA
CUDA.functional()
CUDA.devices()
```

Device numbers are local to the process and can be remapped by `CUDA_VISIBLE_DEVICES`. Check [where the solver expects the data and weights](/reference/recon-hoop#solver-and-storage-choices) before moving arrays to a GPU.

For a memory error, account for factors, coil maps, input data, NFFT plans,
solver vectors and temporary buffers. Rank workers store their assigned
factor columns, including replicas required by some schedules.
`normal_sample_batch_size` limits sample workspaces only in rank mode.
Pruned rank execution requires the full batch. See [multi-GPU execution](/guide/multi-gpu)
and [LowRank limits](/reference/highorderlowrankop).

## Large-operator replacement

Close the parent operator and release references to it before constructing a replacement.

```julia
close(op)
op = nothing
GC.gc()
```

`@rebuild_HOOp` provides this replacement sequence. A direct assignment can keep the previous value alive while the new constructor runs. The parent owns the workers. Closing a normal view alone leaves them running. See [resource lifecycle](/reference/resources).

## CUDA memory reporting

Allocator-reserved memory can remain visible after live workspaces are released. Separate active allocations from pool reservation when investigating memory use. `CUDA.reclaim()` releases unused pool memory. Live objects retain their allocations.

For a reproducible failure report include a small input, the code revision, package and Python versions, GPU identities, selected backend, full exception and whether it occurs during construction, evaluation or cleanup. Check the relevant API page for known input and backend restrictions.
