# Direct Shared LowRank

Direct Shared builds a single spatial basis for the residual phase across
all readouts. Its **Per-readout strategy** checks each readout separately
but still produces one shared basis. The [Per-readout method](/guide/per-readout)
keeps a separate basis for each readout.

The [Per-readout strategy and the default Global policy](/theory/joint-adaptive-low-rank#method-overview) first build a
larger spatial basis from phase snapshots. [Dual Region](/guide/direct-shared-global#method-overview) builds a temporal dictionary from sampled
phase rows and columns.
[Weighted CUR](/theory/weighted-cur#method-overview) samples rows and columns of the phase matrix, then uses their
intersection to compute a temporal factor. It rounds this factor before
fitting the spatial factors.

**Direct** describes how the method constructs the shared basis. Explicit
phase summation, the Explicit CUDA `backend=:direct` and an exact SVD of
the full matrix are separate operations.

| Strategy | Ordering and construction | Rank acceptance |
|:--|:--|:--|
| [Per-readout](/guide/direct-shared-per-readout) | Select a rank from successive prefixes of the snapshot basis, then fit all ADC rows | Sampled per-readout checks, then post-selection audit |
| [Global, default policy](/guide/direct-shared-global) | Fit all time rows to a parent, then rotate and recompress its coefficients with blocked FP64 QR/SVD | Paired global residual checks and bounded expansion |
| [Global, Dual Region](/guide/direct-shared-global#dual-region-policy) | Select ADC and voxel anchors, then rotate the weighted temporal dictionary | Separate mask and ROI checks |
| [Global, Weighted CUR](/guide/weighted-cur) | Decompose a weighted phase intersection and refit coefficients after time-factor rounding | Fixed or adaptive rank, then held-out mask and ROI checks |

All four paths produce $H\approx QS^H$ for the same
[residual modulation](/theory/low-rank#residual-encoding-matrix). A small
global average can hide a poorly represented readout or high-offset region.
If individual readouts or high-offset voxels matter for your application,
choose a strategy that checks them separately.

```julia
report = Ref{Any}()
op = HighOrderLowRankOp(grid, kspha, times;
    method=:direct_shared, strategy=:per_readout,
    fieldmap, csm, mask, arrayType=Array, joint_basis_report=report,
)
@show maximum(report[].audit_errors) maximum(report[].roi_errors)
```

Omitting `strategy` selects `:per_readout`. This strategy checks up to 128
voxels with the largest absolute static frequency offsets left after excluding
the fitting pool and each panel's random voxels. Supply `joint_roi_tol` to
make this check mandatory. The example shows the largest errors on the
random voxels and high-offset voxels. They can occur in different readouts.

Global requires `epsilon_H` in $(0,1)$. By default, Dual Region and
Weighted CUR select `cld(count(mask), 100)` voxels with the largest
absolute offsets. Only Weighted CUR exposes
[custom ROI indices](/guide/weighted-cur#choose-an-roi) through the public
constructor. Direct Shared rejects post-construction recompression, which
could change the checked factors.

## Fixed-rank controls

To specify the rank through the public API, use [Weighted CUR](/guide/weighted-cur)
with `adaptive_options=(; fixed_rank=R)`. The rank must still pass the
development and held-out checks.

The internal function `HighOrderMRI.joint_fixed_spatial_basis` supports
`ordering=:snapshot` and `:coefficient`. With coefficient ordering, both the
parent rank and the retained rank are fixed. The function returns residual
factors in host memory and skips rank search, acceptance testing and
expansion. The resulting `empirical_status=:not_evaluated` means the
tolerance was never checked.

Factor-level controls are internal tools for testing construction and rank
selection. Configure operators through `method` and `strategy`. See the
[Global derivation](/theory/joint-adaptive-low-rank),
[API](/reference/highorderlowrankop) and [LowRank method guide](/guide/low-rank).
