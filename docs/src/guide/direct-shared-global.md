# Direct Shared: Global strategy

The default policy constructs a snapshot parent, fits coefficients for all actual time rows, then
rotates and recompresses the coefficients using blocked FP64 QR and a small SVD.
Rank selection evaluates residuals against the original pure residual phase,
not coefficient-tail energy alone. Select it with
`method=:direct_shared, strategy=:global`.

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

`epsilon_H` targets global relative Frobenius error of the residual phase
matrix over all samples/readouts and masked voxels. First-order Fourier terms,
zeroth-order temporal phase, center corrections, CSM, normalization and
reconstruction weights are excluded from this target. It is not a worst-readout,
ROI or image-error target.

Under the default policy, both selection and acceptance samples participate in selecting the final rank.
The rule `sqrt(mean(loss)+4SE)` is empirical; it is not a probability bound.
`empirical_status=:passed` keeps `certification_status` and
`external_audit_status` at `:not_requested`. A fresh saved-factor audit requires
a separately declared evaluation, not reinterpretation of the selection data.

`shared_rank_max` caps the parent width; the selected final rank cannot exceed
that width. It does not request a particular final rank. On failed
checks, diagnostics may expand fitting samples, parent width or snapshots
within `adaptive_options` budgets. Failure fills the report and the operator
constructor throws. `max_seconds` is checked between attempts, not inside a
CUDA call. Construction-memory estimates are approximate.

`joint_snapshots` and `joint_samples` configure the Per-readout strategy.
For Global, set `snapshots` and `sample_count` in `adaptive_options` instead.
`joint_roi_tol` is unsupported by Global and a non-`nothing` value raises an
error; it cannot be moved into `adaptive_options`. The default Global policy uses the global
`epsilon_H` target rather than an ROI gate. The Per-readout strategy and its
`shared_basis_tol` retain their original meanings.

See the [derivation and limitations](/theory/joint-adaptive-low-rank). The
internal coefficient fixed-rank control holds the parent and retained ranks
fixed, separating the Global rank-selection policy from its completed factors.

## Dual-region policy

Select `policy=:dual_region` to fit a single basis across all readouts and
apply the same relative phase tolerance to the whole mask and its high-offset
region (the top 1% by absolute field offset). Each spatial stratum must
contain at least five voxels, and the readouts must provide enough distinct
interior ADCs for the four disjoint panels. The policy uses the physical
residual phase, covers readout boundaries during training and validates the
deployed factors on two held-out panels. The reported region errors are
sampled relative Frobenius errors, expressed as fractions.

```julia
report = Ref{Any}()
op = HighOrderLowRankOp(grid, kspha, times; fieldmap, csm, mask,
    method=:direct_shared, strategy=:global, policy=:dual_region,
    epsilon_H=5e-4, arrayType=CuArray, gpus=[0], joint_basis_report=report)
```

Omit `shared_rank_max` to select the rank within the available resource
budget, or pass an integer to impose a hard ceiling. The initial four levels
use (ADC count, fit voxel count, parent width) of (96, 256, 64),
(192, 512, 128), (320, 768, 208) and (512, 1024, 320).
Set `adaptive_options=(; max_extra_tiers=0)` to reproduce this four-level
budget. Selection and post-deployment development checks use a margin of
`0.82 * epsilon_H`. The held-out panels use `epsilon_H`; an independent failure
ends construction. Inspect `joint_basis_report[]` for the selected rank,
region errors and the reason for a failed construction.

The default allows one additional level, with each construction budget
increased by a factor of 1.5. `memory_fraction`, `max_memory_bytes` and
`max_seconds` in `adaptive_options` bound resource use. An accepted rank
is fixed throughout the subsequent reconstruction.

Seeded host index draws use NumPy through the package’s existing PyCall dependency.

By default the spatial factor uses dense `ComplexF32` storage. Set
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

Set `policy=:weighted_cur` to construct the basis from a weighted phase
intersection instead of the snapshot parent used by Dual Region. The fit
uses the deployed ComplexF32 time factor. Use
`adaptive_options=(; fixed_rank=...)` for a specified rank or leave it unset
to select rank on the development panel. The actual dense or Packed24 factors
are then checked on reserved time and spatial indices. The default
`roi_weight=0.25` adds mass to the ROI in the cross. Using `roi_weight=0.0`
keeps the population sampling correction and both audit regions.
[Weighted CUR parameters and examples](/guide/weighted-cur)
