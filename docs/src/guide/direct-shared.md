# Direct Shared LowRank

Direct Shared constructs residual phase factors shared across readouts. The
snapshot-based policies start from a common spatial parent. Weighted CUR
starts from a sampled phase intersection and fits the spatial factors from
the rounded temporal factor.

**Direct refers to shared-basis construction.** It does not mean an explicit
phase summation, the Explicit CUDA `backend=:direct`, or a full-matrix exact SVD.

| Strategy | Ordering and construction | Rank acceptance |
|:--|:--|:--|
| [Per-readout](/guide/direct-shared-per-readout) | Snapshot prefixes; all-time fitting after rank selection | Sampled per-readout checks, then post-selection audit |
| [Global, default](/guide/direct-shared-global) | Fit all time rows to a parent, then rotate and recompress its coefficients with blocked FP64 QR/SVD | Paired global residual checks and bounded expansion |
| [Global, Dual Region](/guide/direct-shared-global#dual-region-policy) | Build a phase-geometry snapshot parent within a bounded resource schedule | Separate mask and ROI checks |
| [Global, Weighted CUR](/guide/weighted-cur) | Decompose a weighted phase intersection and refit coefficients after time-factor rounding | Fixed or adaptive rank, then independent mask and ROI checks |

The policies share the physical residual phase model and the low-rank
reconstruction executors. Their dictionaries, fits and acceptance rules
depend on the selected policy.

```julia
op = HighOrderLowRankOp(grid, kspha, times;
    method=:direct_shared, strategy=:per_readout,
    fieldmap, csm, mask, arrayType=Array,
)
```

Omitting `strategy` here preserves the Per-readout strategy. A Global strategy
must explicitly supply `epsilon_H`. Both return the same public low-rank
operator representation and use the existing NFFT execution machinery.
Post-validation Incremental Shared recompression options are rejected for
Direct Shared; they must not silently invalidate the reported checks.

## Fixed-rank controls

The internal `HighOrderMRI.joint_fixed_spatial_basis` control supports
`ordering=:snapshot` and `:coefficient`. The coefficient control fixes both
parent rank and retained rank. It returns host residual factors and performs
no rank search, acceptance test or expansion. Its
`empirical_status=:not_evaluated` is not a tolerance pass.

Factor-level controls are internal tools for testing construction and rank
selection. Configure operators through `method` and `strategy`. See the
[Global derivation](/theory/joint-adaptive-low-rank),
[API](/reference/highorderlowrankop) and [LowRank method guide](/guide/low-rank).
