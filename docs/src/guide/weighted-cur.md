# Weighted CUR

Weighted CUR (W-CUR) is a policy for the Global strategy of Direct Shared.
It samples rows (acquisition times) and columns (masked voxels) of the
residual modulation matrix $H$. You can give a region of interest (ROI)
extra weight in the fit. Whether you specify the rank or let the policy
select it, the final factors must pass separate checks on held-out samples
from the mask and the ROI. The [method overview](/theory/weighted-cur#method-overview)
shows where rounding enters the fit and which samples determine the rank.

## Use the policy

This CPU example uses synthetic data to build two operators. One uses
dense factors with an adaptively selected rank. The other uses Packed24
storage with a fixed rank. The example applies the forward and weighted
normal operators in both cases.

```julia
using HighOrderMRI

Base.include(@__MODULE__, joinpath(pkgdir(HighOrderMRI), "demo", "WeightedCUR.jl"))
adaptive, fixed = weighted_cur_example("cpu", [0])
```

The example sets `roi_fraction=0.2` and fixes the rank at 5 for Packed24.
The grid and coefficients use matching length units. With
coordinates in metres, supply first- and second-order coefficients in
cycles/m and cycles/m², respectively. The demo passes the diagonal of
$W^HW$ as `weights` to `normalOperator`. Pass a vector of raw weights, one per ADC row, to
`recon_HOOp`.

For matching `Float32` inputs and `ComplexF32` coil maps, the following
constructor uses the default ROI.

```julia
report = Ref{Any}()
op = try
    HighOrderLowRankOp(grid, kspha, times; fieldmap, csm, mask, arrayType=Array,
        method=:direct_shared, strategy=:global, policy=:weighted_cur,
        epsilon_H=0.01, shared_rank_max=128, joint_basis_report=report)
catch
    if isassigned(report)
        @show report[].failure_reason
    end
    rethrow()
end
try
    @show report[].rank report[].mask_error report[].roi_error
    @show report[].local_errors.endpoints report[].local_errors.tail
    data = op * vec(image)
finally
    close(op)
end
```

This call uses adaptive rank selection and dense CPU factors. To test a
specified rank, set `adaptive_options=(; fixed_rank=14)` and keep the same
tolerance. `shared_rank_max` defaults to 128 in either mode. Each trial rank
gets its own weighted fit. The builder constructs one complete factor pair
for the selected rank. A failed final check ends construction.

You can also run the synthetic example from the package directory.

```bash
julia --project=. demo/WeightedCUR.jl cpu
julia --project=. demo/WeightedCUR.jl single 0
julia --project=. -t 4 demo/WeightedCUR.jl rank 0,1
julia --project=. demo/WeightedCUR.jl cpu 0 0.0
```

CUDA device IDs start at zero and follow the order of devices visible to
Julia. When calling the constructor directly, use `arrayType=CuArray`.
With [Pruned VkFFT](/guide/accelerated-nufft#rank-workers), standard multi-GPU
execution distributes work across coils and modes by default.
Set `normal_distribution=:rank` without a schedule to split by rank.
To split by coil with Pruned VkFFT, set `normal_distribution=:channel` and
`normal_method=:batched`, and omit `schedule` from `normal_options`.
Both Pruned VkFFT paths require 3D `Float32` shared factors and the
[native libraries](/guide/accelerated-nufft#build-the-native-resources).
Rank sharding keeps a master copy of the factors in host memory. With a
[coil split](/guide/accelerated-nufft#coil-batches), each participating
GPU holds the complete shared factors.

With the [four-coil schedule](/guide/multi-gpu#pruned-fft-on-rank-workers),
fixed-rank Packed24 construction can return complete factor shards to the
host. The report fields `deployment.temporal.shard_resident` and
`deployment.spatial.shard_resident` indicate whether each projection used
this path. In either case, the fit uses the rounded temporal rows and the
audit reads the stored spatial factor.

## Choose an ROI

By default, the ROI contains the 1% of masked voxels with the largest
absolute off-resonance values in `fieldmap`. These voxels may lie outside
the anatomy of interest. If the field map is constant, the default ROI
contains the first masked voxels in linear order. To target a region defined by a registered Boolean `anatomical_roi`,
convert the overlap with the reconstruction mask to one-based positions
**within the masked voxel list**.

```julia
@assert size(anatomical_roi) == size(mask)
roi_indices = findall(vec(anatomical_roi)[vec(mask)])
@assert 3 <= length(roi_indices) <= count(mask) - 3
options = (; roi_indices, roi_weight=0.25, retain_indices=true)
```

Pass `adaptive_options=options` to the constructor above. For example, if
the mask keeps full-grid positions `[2, 4, 5, 7, 8, 9]`, an ROI at `[4, 7, 9]`
uses `roi_indices=[2, 4, 6]`. Keep the reconstruction mask unchanged so
that its support and $1/\sqrt{N_v}$ normalization stay fixed. Compare
reconstructed images in the same anatomical region separately.

## Construction options

| `adaptive_options` key | Default | Meaning |
|--|--|--|
| `time_samples` | `1024` | Requested ADC rows after reserving the development and audit supports. |
| `space_samples` | `512` | Requested masked voxels, with roughly one quarter drawn from the ROI when available. |
| `roi_fraction` | `0.01` | Fraction with largest absolute field offset, rounded up. Ties use ascending masked voxel ordinal. |
| `roi_indices` | `nothing` | Explicit unique, one-based ordinals in the masked voxel list. Takes precedence over `roi_fraction`. |
| `roi_weight` | `0.25` | Additional ROI mass in the weighted cross. Use `0.0` for Rounded CUR with the whole-mask population objective. |
| `fixed_rank` | `nothing` | Request one exact rank or let the development checks select it. |
| `spatial_storage` | `:dense` | Use dense `ComplexF32`, or set `:packed24`. |
| `memory_fraction` | `0.7` | Fraction of free construction memory considered on the host and each device. |
| `max_memory_bytes` | `nothing` | Optional upper byte limit on these construction budgets. |
| `max_seconds` | `1800.0` | Cooperative construction deadline, checked at stage and projection tile boundaries. |
| `retain_indices` | `false` | Include the realized indices, sample weights and evaluation supports in the report. |

Weighted CUR uses `Float32` physical arrays and `ComplexF32` temporal
factors. The weighted cross, SVD and spatial least-squares fit use FP64
arithmetic. Packed24 stores one FP32 scale per mode for each group of 32
consecutive masked voxels, including any shorter group at the end. The
report omits factor arrays and device buffers. It records the actual
dictionary size, selected rank, conditioning, deployment details, time
spent in each stage and the reason for any failure.
The development calculation and final temporal calibration must agree within
`8eps(Float32)` in relative Frobenius norm. The fit uses the final factor's
actual calibration rows.

The ROI and its complement each need at least three voxels for training,
development and audit. With the default 1% ROI this requires at least 201
masked voxels. Smaller masks may need explicit ROI indices or a larger
`roi_fraction`. At least two interior ADCs must remain across all readouts
after excluding endpoints. Request at least one ADC row and two voxels. Counts are capped by availability.

## Interpret the report

`epsilon_H=0.01` requires `mask_error` and `roi_error` to be at most 1%
on reserved interior ADCs and voxels. These errors measure the RMS complex
difference between residual modulations. They are dimensionless. The
[whole-mask score](/theory/weighted-cur#what-the-audit-measures) includes
the ROI at its actual population fraction, regardless of `roi_weight`.

`local_errors.endpoints` and `local_errors.tail` each sample up to 256 ADCs
across readouts. The endpoint pool contains each readout’s first and last
ADC. The tail pool contains its last `max(1, nSam ÷ 100)` ADCs. Both use
audit voxels and report any overlap with training or development ADCs.
These diagnostics can exceed `epsilon_H` even when both region checks pass.

The reported phase error applies only to the sampled entries. It does
not predict image NRMSE, identify the largest individual phase error or
bound the error at every matrix entry. The reconstruction data weights and
regularization retain their usual meaning. Construction budgets apply to
factor generation. Allow additional memory for NUFFT plans, distributed
execution, solver vectors and any full-size residual diagnostics.

For `:rank_unavailable` or `:development_tolerance`, inspect
`resolved_rank`, `attempts` and the realized dictionary sizes. Increase
`time_samples` or `space_samples` if the chosen dictionary limits accuracy,
or raise `shared_rank_max` if the requested precision requires a larger rank.
For `:independent_tolerance`, read `mask_error` and `roi_error` separately
before selecting a new configuration. The constructor does not use the audit
to retry a rank. Use an additional independent sample for research comparisons
after tuning on an earlier audit. For `:memory_budget` or `:time_budget`,
inspect the construction budget, storage choice and recorded stage before
starting another build.

## Compare Rounded CUR and Weighted CUR

At `roi_weight=0.0`, the same two spatial strata retain their original
population masses, and the ROI remains an independent acceptance criterion.
For a paired comparison, hold the data, mask, ROI, seed, dictionary sizes,
`fixed_rank`, tolerance, and storage fixed. With `retain_indices=true`,
compare `report[].selected_indices.t` and `report[].selected_indices.j` for
the two builds before comparing errors. Changing `roi_weight` leaves the
training and audit samples unchanged.
Report any failed checks and use the same reconstruction weights for both
methods. See the [derivation](/theory/weighted-cur).
