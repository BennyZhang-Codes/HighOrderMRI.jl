# Scientific validation strategy

Compare the low-rank and explicit operators to measure the numerical error
for a given encoding model. To assess how well the model describes the
acquisition, use independent measurements of the fields, timing, geometry
or object.

## Evidence hierarchy

| Question | Comparison | Main observation |
| --- | --- | --- |
| Are conventions consistent? | Compare explicit encoding with a small, independently assembled matrix, then compare CPU and CUDA results | Sign, basis order, centring, normalization and indexing |
| How accurate are the phase factors? | Reconstructed residual phase against the original $H$ | Complex phase error on the stated time and voxel support |
| How accurate is the Fourier step? | Nonuniform FFT (NFFT) against a direct Fourier sum, with residual phase identically one | Node scaling, sign, centring and interpolation error |
| What changes in the full operator? | LowRank against a fixed explicit model | Forward, adjoint and weighted normal errors including coils and NFFT |
| What changes in the image? | Matched solves using identical measurements | Convergence, complex image error and spatial pattern of discrepancies |
| Does the model describe the acquisition? | Independent simulation, measured field reference or calibrated phantom | Physical agreement under the tested acquisition conditions |

Use the [reconstruction conventions](/guide/reconstruction-protocol) and
[symbols](/theory/symbols) throughout the comparison.

## Independence of the reference

On a small grid, assemble the [encoding equation](/theory/encoding-model#signal-model)
directly in complex double precision. Write out the basis polynomials when
checking row order. A reference that calls the production basis routine shares
any error in that routine. To check only the inverse solver, assemble $A$
by applying the operator to unit vectors. For scalar L2 regularization with
$\lambda>0$, solve the augmented least-squares problem by QR,

$$
\min_x\left\|
\begin{bmatrix}WA\\ \sqrt{\lambda}I\end{bmatrix}x-
\begin{bmatrix}Wy\\0\end{bmatrix}
\right\|_2^2.
$$

For $\lambda=0$, check the rank of $WA$. If it is deficient, compare
weighted predictions and residuals, or specify a common minimum-norm convention
before comparing images.

## Phase and Fourier checks

**Residual phase.** Compare the final approximation $\widehat H$ with the
original complex modulation $H$ on the same indices. For a set $\Omega$ of
sample–voxel pairs, report

$$
e_{H,\Omega} =
\left(\frac{1}{|\Omega|}\sum_{(u,v)\in\Omega}
|\widehat H_{uv}-H_{uv}|^2\right)^{1/2}.
$$

This is relative Frobenius error on that support because $|H_{uv}|=1$.
Use all entries when feasible. For sampled estimates, state the sampling
scheme and weight strata by their population fractions when estimating
whole-mask mean squared error. Report errors separately in regions with large off-resonance.
Use the same factor precision and decoding as in the reconstruction. Undo
[phase folding](/theory/low-rank#final-residual-representation) before
comparing stored shared factors with $H$. For row $u=j+(i-1)N_t$,
recover the pure approximation using

$$
\widehat H_{uv}=\sqrt{N_v}\,
\overline{d_{0,ji}c_{\mathrm{ctr},ji}}
\sum_{r=1}^R q_{ur}\overline{S_{vr}}.
$$

Use $c_{\mathrm{ctr},ji}=1$ when centring correction is disabled.
For Per-readout, use the corresponding readout's $L$ spatial columns.

**Fourier step.** Keep the non-Cartesian trajectory and set the static field,
zeroth order and all residual terms to zero, including $k_z z$ in 2D.
Omit concomitant fields. For a unit-sensitivity coil and an off-centre point
source of unit amplitude at $\mathbf r_0$ inside the mask, the expected sample is
$\exp(\mathrm{i}2\pi\mathbf k\cdot\mathbf r_0)/\sqrt{N_v}$.
Test odd and even sizes with unequal spacings. Compare the NFFT directly
with this sum using the [package centring convention](/theory/encoding-model#nfft-sign-and-centring).
If using the complete LowRank path, verify that it represents the constant
residual accurately before attributing any discrepancy to the NFFT.

## Operator-level checks

Draw independent complex image and sample probes $x$ and $y$ and reuse them
across implementations. Keep the mask, coil maps, physical coefficients,
sample times and weights identical. Measure

$$
\varepsilon_{\mathrm{fwd}}
=
\frac{\lVert A_{\mathrm{test}}x-A_{\mathrm{ref}}x\rVert_2}
{\lVert A_{\mathrm{ref}}x\rVert_2},
$$

$$
\varepsilon_{\mathrm{adj}}
=
\frac{\lVert A_{\mathrm{test}}^Hy-A_{\mathrm{ref}}^Hy\rVert_2}
{\lVert A_{\mathrm{ref}}^Hy\rVert_2},
$$

and, for iterative reconstruction, the weighted normal-operator error

$$
\varepsilon_{\mathrm{normal}}
=
\frac{
\lVert
A_{\mathrm{test}}^H W^H W A_{\mathrm{test}}x
-
A_{\mathrm{ref}}^H W^H W A_{\mathrm{ref}}x
\rVert_2
}
{
\lVert
A_{\mathrm{ref}}^H W^H W A_{\mathrm{ref}}x
\rVert_2
}.
$$

To check an optimized normal operator, compute the same result in three
steps. Apply the forward operator, multiply each coil’s k-space samples by
`abs2.(w)`, then apply the adjoint of the **same** operator. Compare the weighted right-hand side $A^H W^H W y$
separately. This isolates weighting and distributed reductions from the
approximation of $A$.

Check adjointness for each operator using

$$
\varepsilon_{\mathrm{ip}}
=
\frac{|\langle Ax,y\rangle-\langle x,A^Hy\rangle|}
{\max(|\langle Ax,y\rangle|,|\langle x,A^Hy\rangle|,\epsilon)}.
$$

Use unaligned complex values, state the numerical floor $\epsilon$ and repeat
with several probes to avoid a nearly vanishing inner product. Report an
absolute error when a reference norm vanishes. A matched forward and adjoint
can pass this identity while sharing a sign or coordinate error.

## Low-rank comparison baselines

The per-readout factorization combines singular-vector separation of higher-order encoding with randomized SVD. [[2]](/references#ref-2) [[4]](/references#ref-4)

Use the explicit model as the common numerical reference. To measure the
extra error from incremental sharing, match the local rSVD settings, seed
and readout order to a Per-readout run. On a small problem, a truncated SVD
of the full $H$ gives the minimum Frobenius error at a given rank. The
Direct Shared Global strategy uses sampled construction and can differ from
that optimum. See [Low-rank shared subspace](/theory/low-rank).

### What to record for each method

Record the seed, precision, actual rank, storage format, rank cap where
applicable, and failed attempts. For Direct Shared, create
`report = Ref{Any}()`, pass `joint_basis_report=report` and save `report[]`
after construction.

| Method | Settings and interpretation |
| --- | --- |
| [Per-readout](/guide/per-readout) | Record `L_rank`, rSVD oversampling, backend, finalization and distribution. Report error by readout, including the worst readout. |
| [Incremental Shared](/guide/incremental-shared) | Include the same local rSVD settings, `shared_basis_tol`, final shared rank, any sampled refit and final recompression weights or tolerance. The sharing tolerance applies to retained local factors. |
| [Direct Shared, Per-readout](/guide/direct-shared-per-readout) | Record `joint_snapshots`, `joint_samples`, `shared_basis_tol` and any `joint_roi_tol`. Validation and audit voxels can overlap. Inspect `disjoint_times` for reused time points. |
| [Global, default policy](/guide/direct-shared-global) | Record `epsilon_H`, parent width and sampling budgets. Both selection and acceptance samples help choose rank. Use a new sample for the final audit. |
| [Global, Dual Region](/guide/direct-shared-global#dual-region-policy) | Record `epsilon_H`, the selected tier and errors on both held-out panels for the full mask and the top 1% by absolute field offset. |
| [Global, Weighted CUR](/guide/weighted-cur) | Record `epsilon_H`, realized time and voxel counts, ROI definition, `roi_weight`, fixed or adaptive rank, and whole-mask and ROI audit errors. Endpoint and tail checks can reuse ADC states and use separate spatial sites. |

If an audit influences a new choice of rank, policy or sampling budget, keep
that result with the tuning history and evaluate the final configuration on
fresh samples. A held-out phase check assesses entries of the same model.
It cannot establish accuracy on a different acquisition.

## Reconstruction metrics

Reconstruct the same measurements with each operator. Match the coil
transform, weights, regularization, initialization and stopping rule.
Record the iteration limit and compare the [normal-equation residual and
weighted data misfit](/reference/recon-hoop#checking-convergence). If the
solves stop at very different residuals, repeat at tighter tolerances to
check how much solver error contributes to the image difference.

Use raw complex NRMSE when the reference has the same phase convention.
Predefine the whole-mask and ROI comparisons and show difference maps with
common display limits. Include magnitude NRMSE and SSIM as complementary
[image metrics](/reference/image-metrics#regions-and-alignment). Report a
phase-based construction ROI separately from any anatomical evaluation ROI.

Pair these errors with setup, steady-state product, solver and end-to-end
times, peak host and device memory, hardware and software versions.
See [Performance](/guide/performance) for measurement conventions.

## End-to-end physical validation

Choose an independent measurement for the quantity of interest, such as
known phantom landmarks for displacement or separately measured trajectories
for timing. State which calibrations the reference and reconstruction share.
Record the field source, basis calibration and units, ADC time origin and
delay convention, interpolation, spatial frame, static field map, coil
estimation and reconstruction settings.

To [isolate individual field orders](/guide/reconstruction-protocol#isolate-one-field-order-at-a-time),
compare `recon_terms="0100"`, `"0110"` and `"0111"` using the same 16-row
coefficients and the same data demodulated for zeroth-order phase. Hold
the static field map, concomitant terms, weights and solver fixed. A
nominal-versus-measured comparison that also changes demodulation and
density compensation measures the combined effect of those choices.

Concurrent field monitoring and GIRF-based system characterization are established approaches for measuring or predicting the spatiotemporal encoding fields. [[6]](/references#ref-6) [[7]](/references#ref-7) To quantify absolute encoding accuracy, compare the reconstructed quantity with an independent measurement or a simulation with known ground truth.

## Interpretation and scope

The following studies describe higher-order reconstruction, singular-vector separation, field modelling and randomized SVD. [[1]](/references#ref-1) [[2]](/references#ref-2) [[3]](/references#ref-3) [[4]](/references#ref-4)

The package combines explicit encoding, matrix-free per-readout factorization,
shared spatial bases, global-trajectory NFFTs, and GPU execution. Assess each
method at the relevant validation level and report the data, approximation
settings and hardware used for quantitative comparisons.
