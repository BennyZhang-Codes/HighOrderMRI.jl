# Incremental Shared LowRank

Incremental Shared is the default LowRank method. It builds local rSVD
factors and [merges their spatial directions into one basis](/theory/low-rank#method-overview),
readout by readout. The following example uses `Float32` inputs.

```julia
op = HighOrderLowRankOp(grid, kspha, times;
    method=:incremental_shared,
    fieldmap, csm, mask, arrayType=Array,
    L_rank=8, rsvd_oversample=5, rsvd_seed=1234,
    shared_basis_tol=1f-2, shared_rank_max=128,
)
```

Each readout retains eight local modes in this example. The sketch size must satisfy
`L_rank + rsvd_oversample <= min(size(times, 1), count(mask))`.
At each merge, the 1% tolerance targets the estimated relative Frobenius residual
of the retained spatial factor $V_{i,L}\Sigma_{i,L}$. Reducing
`shared_basis_tol` cannot recover modes discarded by the local rSVD.

When the basis grows, earlier coefficient blocks receive zero padding.
Readout order can therefore affect `size(op.basis, 2)`, the final shared rank.
If the merge needs more than `shared_rank_max` columns, construction fails.
See the [error derivation](/theory/low-rank#two-stage-approximation-error).

## Optional sampled construction and refitting

For a CUDA problem with at least 64 readouts, the following settings train
the basis on 64 representative readouts and fit temporal coefficients for
every ADC. The fit needs at least as many distinct masked voxels as the
shared rank before recompression. The sampled basis must have full column
rank at the precision of the fit.

```julia
report = Ref{Any}()
op = HighOrderLowRankOp(grid, kspha, times;
    method=:incremental_shared,
    fieldmap, csm, mask, arrayType=CuArray, gpus=[0,1],
    rsvd_distribution=:voxel, rsvd_backend=:kernel, rsvd_finalize=:gram,
    shared_readout_count=64, shared_fit_samples=512,
    shared_basis_report=report,
)
@show report[].selected_readouts report[].fit_condition
@show report[].phase_check.relative_error report[].phase_check.spatial_training_disjoint
```

Only `shared_fit_samples` enables [refitting](/theory/low-rank#sampled-construction-and-coefficient-refitting)
and populates `shared_basis_report`. Omit `shared_readout_count` to train on
all readouts. The sampled phase check is diagnostic. If the fit used every
masked voxel, the check reuses those voxels and `spatial_training_disjoint`
is `false`. The default path omits both options and keeps the original
local temporal projections.

## Optional final recompression

Use `global_basis_rank` to fix the final shared rank or `global_basis_tol`
to limit truncation error relative to the existing shared factors. The two
settings are mutually exclusive. For weighted compression, pass nonnegative,
already squared sample weights as `global_basis_weights=abs2.(w)`, where
$w$ holds $N_tN_{\mathrm{ro}}$ raw weights for one coil. Their squared
magnitudes must sum to a positive finite value. Set
`global_basis_coil_weighting=true` to include coil sensitivity energy as
well. Reconstruction weights are specified separately.
See [weighted recompression](/theory/low-rank#fixed-rank-and-weighted-recompression)
for the metric and factor transformations.

When refitting and recompression are both active, compare
`report[].phase_check.relative_error` before recompression with
`report[].compressed_phase_check.relative_error` afterwards. Both compare
with the original residual modulation on sampled entries.
`report[].compression.relative_error` estimates the extra truncation relative
to the existing factors in the chosen metric. Use a separate
[image comparison](/guide/validation) to assess reconstruction accuracy.

The shared factors support standard and batched CUDA execution, as well as
the optional pruned FFT. See the [operator reference](/reference/highorderlowrankop)
and [multi-GPU guide](/guide/multi-gpu) for supported combinations.
