# Weighted CUR

Set `policy=:weighted_cur` with `method=:direct_shared, strategy=:global` to
construct the shared low-rank basis from a weighted phase intersection. The
existing forward, adjoint and normal operators consume the completed basis.
Incremental Shared remains the default LowRank method.

## Use the policy

```julia
report = Ref{Any}()
op = HighOrderLowRankOp(grid, kspha, times; fieldmap, csm, mask,
    method=:direct_shared, strategy=:global, policy=:weighted_cur,
    epsilon_H=0.01, shared_rank_max=128, joint_basis_report=report)
try
    @show report[].rank report[].mask_error report[].roi_error
    data = op * vec(image)
finally
    close(op)
end
```

This call uses adaptive rank selection and dense CPU factors. To reproduce a
specified rank, set `adaptive_options=(; fixed_rank=14)` and keep the same
tolerance. `shared_rank_max` bounds the rank in either mode. Each tested rank
gets its own weighted fit. Construction makes one complete factor pair for
the selected rank and checks that pair on reserved samples. A failed check
ends construction, with details in the report.

The package includes a complete generated-data example. Run these commands
from the package directory.

```bash
julia --project=. demo/WeightedCUR.jl cpu
julia --project=. demo/WeightedCUR.jl single 0
julia --project=. -t 4 demo/WeightedCUR.jl rank 0,1
```

The CUDA indices are zero-based ordinals in the devices visible to Julia.
Use `arrayType=CuArray` in a direct constructor call. Choose
`normal_distribution=:rank` for rank sharding or `:channel` for coil sharding
under the existing execution constraints. Rank sharding retains host master
factors. Standard single and channel execution require resident shared
factors on the relevant devices. The optional batched backend has the same
3D Float32 and library constraints as other shared-basis policies.
[Multi-GPU execution](/guide/multi-gpu)

## Construction options

| `adaptive_options` key | Default | Meaning |
|--|--|--|
| `time_samples` | `1024` | Requested ADC rows after reserving the development and audit supports. |
| `space_samples` | `512` | Requested masked voxels, with roughly one quarter drawn from the ROI when available. |
| `roi_fraction` | `0.01` | Fraction with largest absolute field offset, rounded up. Ties use ascending masked voxel ordinal. |
| `roi_indices` | `nothing` | Explicit unique, one-based ordinals in the masked voxel list. Takes precedence over `roi_fraction`. |
| `roi_weight` | `0.25` | Additional ROI mass in the weighted cross. Use zero to give the original mask equal voxel mass. |
| `fixed_rank` | `nothing` | Request one exact rank or let the development checks select it. |
| `spatial_storage` | `:dense` | Use dense `ComplexF32`, or set `:packed24`. |
| `memory_fraction` | `0.7` | Fraction of free construction memory considered on the host and each device. |
| `max_memory_bytes` | `nothing` | Optional upper byte limit on these construction budgets. |
| `max_seconds` | `1800.0` | Cooperative construction deadline, checked at stage and projection tile boundaries. |
| `retain_indices` | `false` | Include the realized indices, sample weights and evaluation supports in the report. |

Weighted CUR takes Float32 physical arrays and deploys ComplexF32 temporal
factors. The weighted cross, SVD and F0 recovery use FP64 arithmetic. The
spatial pack uses one FP32 scale per mode for every 32 consecutive masked
voxels, including the final short group. The report omits factor arrays and
device buffers. It records the actual dictionary size, resolved rank,
conditioning, deployment details, elapsed stages and failure reason.
The development calculation and final temporal calibration must agree within
`8eps(Float32)` in relative Frobenius norm. The fit uses the final factor's
actual calibration rows.

Each spatial stratum requires at least three voxels for training, development
and audit. Small masks may need explicit ROI indices or a larger ROI fraction.
For a constant field map, the reproducible tie rule defines the ROI. Readouts
must contain enough interior ADCs for distinct development and audit time
supports. Requested sample counts are capped by the available population.

## Interpret the report

`epsilon_H` is a fraction. A value of `0.01` requires both the sampled
whole-mask and high-offset ROI relative complex phase RMS errors to be at most
1%. The final check reads the actual rounded or decoded factors on reserved
interior ADCs and spatial sites. The report shows endpoint and last-1% errors
separately, with counts and any training or development ADC overlap. These
local diagnostics use independent spatial sites and may reuse known time
states.

The reported phase error describes the sampled support. Image NRMSE, the
largest individual phase error, and an error certificate for every matrix
entry require separate evidence. The reconstruction data weights and
regularization retain their usual meaning. Construction budgets apply to
factor generation. Allow additional memory for NUFFT plans, worker
replication and solver vectors. [Derivation](/theory/weighted-cur)
