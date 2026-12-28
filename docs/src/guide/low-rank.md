# LowRank reconstruction

`HighOrderLowRankOp` uses an NFFT for Fourier encoding and approximates the
residual modulation from off-resonance and other field terms. All readouts
encode the same image. The construction method determines which samples
and factors are used to measure approximation error.

## Choose a method by the error you want to check {#construction-controls}

| Goal | Constructor settings | What determines rank |
|:--|:--|:--|
| Keep a separate basis for each readout | [Per-readout](/guide/per-readout) · `method=:per_readout` | `L_rank` fixes each local rSVD rank. No shared compression. |
| Merge local factors one readout at a time | [Incremental Shared](/guide/incremental-shared) · `method=:incremental_shared` (default) | `L_rank` fixes local truncation. `shared_basis_tol` controls the extra error when merging retained spatial factors. |
| Check every readout with one shared basis | [Direct Shared, Per-readout](/guide/direct-shared-per-readout) · `method=:direct_shared` | `shared_basis_tol` applies to the largest sampled readout error. `joint_roi_tol` adds an optional high-offset check. |
| Target average error across all ADCs and masked voxels | [Direct Shared, Global](/guide/direct-shared-global) · `method=:direct_shared, strategy=:global` | Two sets of sampled entries guide rank selection against `epsilon_H`. |
| Check the mask and its highest-offset 1% separately | [Dual Region](/guide/direct-shared-global#dual-region-policy) · add `policy=:dual_region` to Global | A temporal dictionary grows within resource limits. Two held-out panels test both regions against `epsilon_H`. |
| Emphasize a chosen ROI in the fit or test a fixed rank | [Weighted CUR](/guide/weighted-cur) · add `policy=:weighted_cur` to Global | Specify a rank or select it adaptively from the weighted fit. Held-out samples test both the mask and ROI against `epsilon_H`. |

Only [Direct Shared](/guide/direct-shared) accepts `strategy`. It defaults
to `:per_readout` and always produces one shared spatial basis. Its
`:global` strategy requires `epsilon_H`. For example, `epsilon_H=0.01`
targets 1% relative RMS error in the complex residual modulation on the
specified population. An image can have a different error, particularly
in a small region with strong off-resonance. Check the
[operator and reconstruction errors](/guide/validation) separately.

## Input and numerical representation

The coefficient array has shape `(nTerm,nSam,nDyn)` and the time array has
shape `(nSam,nDyn)`. For one readout, the convenience constructor accepts
a coefficient matrix and a time vector. The unknown image spans the full
grid. In the data array, samples vary fastest, followed by readouts and
then coils. For `recon_HOOp`, reshape data to `(nSam*nDyn,nCha)`.

With $N=N_tN_{\mathrm{ro}}$ ADCs per coil and $N_v$ masked voxels, all
shared methods approximate $H\approx QS^H$. The temporal factor $Q$ has
shape $N\times R$ and the spatial factor $S$ has shape $N_v\times R$.
Read the final shared rank as `size(op.basis, 2)`. The field `op.L` stores
the local `L_rank` setting, which Direct Shared does not use for rank selection.

$H$ excludes Fourier encoding on the active axes, coil maps and data weights. In 2D, `kz*z`
stays in $H$ because the NFFT covers only x and y. The operator stores
$S$ in `op.basis` and folds zeroth-order phase, grid-centre correction and
mask normalization into `op.q`. When comparing with $H$, account for
these factors and decode any Packed24 columns. Evaluate only the desired
rows and voxels. See the [factor definitions](/theory/low-rank#final-residual-representation)
and [coordinate scope](/theory/encoding-model#coordinate-scope).

## Construction and execution are separate

| Setting | Role |
|:--|:--|
| `method`, `strategy`, `policy` | Choose the construction and rank checks |
| `rsvd_distribution` | Distribute local rSVD over voxels for independent or incremental factors |
| `gpus` with `arrayType=CuArray` | Select CUDA devices. Dual Region can distribute spatial projection, and Weighted CUR can distribute both temporal and spatial projection. |
| `per_readout_storage` | Resident, CPU-streamed or regenerated independent factors |
| `normal_distribution` | Assign solver work to one device, coil groups, readout groups or rank groups |
| `normal_method` | Standard or supported batched CUDA execution |
| `normal_options` | Enable optional features such as the pruned FFT |

The defaults use CPU arrays and single-device standard execution.
Direct Shared accepts `rsvd_distribution=:auto` or `:single` even when
several devices project the final factors. For supported combinations see the
[execution reference](/reference/highorderlowrankop#choose-setup-and-reconstruction-execution-separately)
and [multi-GPU guide](/guide/multi-gpu).
