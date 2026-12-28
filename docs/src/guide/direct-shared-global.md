<script setup>
import DualRegionFigure from '../.vitepress/theme/DualRegionFigure.vue'
</script>

# Direct Shared: Global strategy

Global selects one shared rank for all readouts. The default policy targets
RMS error over the mask and all ADCs. Use [Dual Region](#dual-region-policy)
or [Weighted CUR](#weighted-cur-policy) when an ROI also needs its own check.

## Default policy

The default policy builds a parent basis from snapshots and fits coefficients
for all ADC rows. It then rotates and recompresses the coefficients using
blocked FP64 QR and a small SVD. Rank selection compares the resulting
approximation with the original complex residual modulation.

```julia
report = Ref{Any}()
op = HighOrderLowRankOp(grid, kspha, times;
    method=:direct_shared, strategy=:global,
    fieldmap, csm, mask, arrayType=Array,
    epsilon_H=0.01, shared_rank_max=128,
    adaptive_options=(; snapshots=128, sample_count=512, initial_parent=32),
    rsvd_seed=1234, rsvd_chunk=4096,
    joint_basis_report=report,
)
```

For $N=N_tN_{\mathrm{ro}}$ ADCs and $N_v$ masked voxels, the target is
$\|H-QS^H\|_F/\sqrt{NN_v}$. At `epsilon_H=0.01` the corresponding mean
squared error is $10^{-4}$. The [residual matrix](/theory/low-rank#residual-encoding-matrix)
excludes zeroth-order phase, NFFT terms, coil sensitivities, normalization
and reconstruction weights.

Both selection and acceptance samples influence the final rank. Each
set samples ADC–voxel pairs uniformly with replacement from the whole
matrix, including entries used during fitting. Each set
must satisfy `sqrt(mean(loss)+4SE) < epsilon_H`, where `loss` is the squared
complex residual and `SE` estimates the standard error of its mean. On
success, `report[].trials[end].selected_e_H` is the sampled RMS on the
acceptance set and `selected_upper` includes the empirical margin.
`empirical_status=:passed` leaves `certification_status` and
`external_audit_status` at `:not_requested`. An independent evaluation
requires fresh samples after the factors have been fixed.

`shared_rank_max` limits the width of the parent basis and thus sets an
upper bound on the final rank. If a check fails, the builder may use more
fitting samples, widen the parent basis or add snapshots, depending on the
diagnostics and the budgets in `adaptive_options`. If the budget is exhausted,
the constructor fills in the report and throws an exception. The builder
checks `max_seconds` between attempts, so a CUDA call can run past the time
limit. Memory estimates for construction are approximate.

The default Global policy takes `snapshots` and `sample_count` in
`adaptive_options`. The [Per-readout strategy](/guide/direct-shared-per-readout)
uses `joint_snapshots` and `joint_samples`. All Global policies reject
a non-`nothing` `joint_roi_tol`.

See the [derivation and limitations](/theory/joint-adaptive-low-rank). The
internal coefficient fixed-rank control holds the parent and retained ranks
fixed, separating the Global rank-selection policy from its completed factors.

## Dual Region policy

Select `policy=:dual_region` to apply `epsilon_H` separately to the full
mask and to the `cld(count(mask), 100)` masked voxels with the largest
absolute static frequency offsets. The public constructor fixes this ROI.
The ROI and its complement each need at least five voxels, so
`count(mask) >= 401`. Each readout needs at least ten
ADCs to leave eight interior samples. Endpoints remain available for training.

### Method overview

<DualRegionFigure />

**Figure 1. Rank selection and independent checks in Dual Region.**
The mask and high-offset ROI each have to pass on both development panels.
The fit can expand within the calibration and dictionary budgets during
development. Once the factors are fixed, the two held-out panels determine
whether to accept them. A failed audit ends construction.

### Construction and budgets

```julia
report = Ref{Any}()
op = HighOrderLowRankOp(grid, kspha, times; fieldmap, csm, mask,
    method=:direct_shared, strategy=:global, policy=:dual_region,
    epsilon_H=5e-4, arrayType=CuArray, gpus=[0], joint_basis_report=report)
```

Omit `shared_rank_max` to select the rank within the available resource
budget, or pass an integer to impose a hard ceiling. The initial four levels
use maximum budgets (ADC anchors, voxel anchors, parent width) of (96, 256, 64),
(192, 512, 128), (320, 768, 208) and (512, 1024, 320).
Set `adaptive_options=(; max_extra_tiers=0)` to reproduce this four-level
budget. Selection uses a margin of `0.82 * epsilon_H`.
Both development panels must give mask and ROI errors strictly
below `0.82 * epsilon_H` for the deployed factors. Two held-out panels then test the deployed factors on
reserved voxels and interior ADCs. Each panel must give both errors strictly
below `epsilon_H`. Failure ends construction. `report[].mask_error` and
`report[].roi_error` give the respective maxima over the two panels,
expressed as fractions. Inspect `report[].independent_errors` for each
panel and `report[].failure_reason` if construction fails.

The default allows one additional level, with each construction budget
increased by a factor of 1.5, subject to the rank cap and available samples.
`memory_fraction` and `max_memory_bytes` in `adaptive_options` limit the
estimated memory requirement. `max_seconds` is checked between levels. An accepted rank
is fixed throughout the subsequent reconstruction.

The host draws sample indices with NumPy through PyCall. A fixed seed
determines the held-out samples, so changing `rsvd_seed` alone leaves the
audit samples unchanged.

The builder accepts `Float32` and `Float64` inputs. It rounds the temporal
and dense spatial factors to `ComplexF32` before checking them. A `Float64`
operator promotes these rounded values for execution. Set
`adaptive_options=(; spatial_storage=:packed24)` to store the real and
imaginary components in 24 bits each, with one FP32 scale per mode and
32 masked voxels. The final phase check decodes these same stored values.

With `arrayType=CuArray`, passing several device IDs in `gpus` distributes
the final spatial projection across those devices. Sampling and rank selection
use the first device. When its memory budget permits, the workers assemble the
factor there. For packed storage, workers can accumulate whole spatial shards
when they fit the host and device budgets, then return them through pinned host
memory for assembly. The workers use aligned tiles when whole shards do not fit
or pinned storage is unavailable. When the assembled factor cannot fit on the
first device, the workers write aligned tiles into host memory.
`normal_distribution=:rank` uses this host master directly and distributes
mode columns for reconstruction. Single and channel-distributed execution
require the full spatial factor on each encoding GPU. The report records the
actual projection devices, assembly location and factor size.

## Weighted CUR policy

With `policy=:weighted_cur`, the builder weights the intersection of sampled
rows and columns of the phase matrix. It fits the spatial factors using the
same rounded `ComplexF32` temporal factor used in reconstruction. Set
`adaptive_options=(; fixed_rank=...)` to specify a rank or omit it to let the
builder select the rank on the development panel. The final check evaluates
the stored dense or Packed24 factors on reserved ADCs and voxels.

The default `roi_weight=0.25` gives the ROI extra weight in the fit.
Setting `roi_weight=0.0` retains the population sampling correction and
both regional checks. See [Weighted CUR parameters and examples](/guide/weighted-cur).
