<script setup>
import WeightedCURFigure from '../.vitepress/theme/WeightedCURFigure.vue'
</script>

# Weighted CUR with rounded temporal factors {#rounded-weighted-cur}

In a CUR approximation, $C$ contains selected columns, $R$ contains
selected rows and $U$ connects them [[31]](/references#ref-31). For MRI the columns describe
voxels and the rows describe ADC samples. Weighted CUR uses the
intersection to find temporal modes and fits the spatial coefficients
to the rounded modes used in reconstruction. Below we use $R$ for
the **rank** and write the selected rows explicitly as $H[T,:]$.

Each coil records $N=N_tN_{\mathrm{ro}}$ samples, and the mask contains
$N_v$ voxels. The real
[residual features](/theory/joint-adaptive-low-rank#common-target-and-phase-contract) $\boldsymbol\alpha_u$ at sample $u$ and $\boldsymbol\beta_v$ at voxel $v$
determine the residual modulation

$$
H_{uv}=\exp\!\left(2\pi\mathrm{i}\,\boldsymbol\alpha_u^T\boldsymbol\beta_v\right),
\qquad H\in\mathbb C^{N\times N_v},\qquad H\approx Q_{32}S^H.
$$

Here $Q_{32}$ is the pure temporal factor $Q$ rounded to `ComplexF32`.
After the residual checks, setup [folds the zeroth-order phase, centre
correction and normalization](/theory/low-rank#final-residual-representation)
into `op.q`. The NFFT and coil maps enter the encoding operator separately.

## Method overview

<WeightedCURFigure />

**Figure 1. Weighted CUR with rounded temporal factors.**
(a) The selected ADC rows $T$ and voxel columns $J$ intersect at the dots.
The weighted SVD determines the temporal directions. Each trial rank has
its own spatial fit, computed from the rounded temporal rows.
(b) Adaptive selection starts at rank one and stops at the first rank
that passes both development checks. A fixed rank gets one attempt.
If no allowed rank passes, construction stops. The final audit uses the
stored factors, including any Packed24 rounding, and never changes the rank.

## Weighted cross and rounded recovery

Take $M$ stratified ADC rows $T$ in acquisition order and $K$ masked voxel
indices $J$. On this page $X$ denotes the weighted intersection and $L$ is a
matrix mapping sampled columns to temporal modes. Write $D_t$ and $D_v$ for
the $M\times M$ and $K\times K$ diagonal matrices of sampling weights.
Split the eligible ADC samples, in acquisition order, into $M$ contiguous
strata of nearly equal size. Draw one row from each stratum. Its weight
is the fraction of eligible samples in that stratum.

For the actual ROI fraction $p$ in the mask, added mass
$\lambda_O=$ `roi_weight` and sampled counts $n_{\mathrm{bg}}$ and
$n_{\mathrm{ROI}}$, the weight per selected voxel is

$$
w_v=
\begin{cases}
(1-p)/n_{\mathrm{bg}} & v\text{ outside the ROI},\\
(p+\lambda_O)/n_{\mathrm{ROI}} & v\text{ inside the ROI}.
\end{cases}
$$

The time weights sum to one. The total spatial weight is $1+\lambda_O$. For $p=0.01$ and the default
$\lambda_O=0.25$, the ROI receives $0.26/1.25=20.8\%$ of the normalized
weight. Setting $\lambda_O=0$ restores the population weights while retaining
stratified sampling. These weights affect construction only. The solver uses
its own data weights $W$.

For a trial rank $1\le R\le\min(M,K)$, the weighted objective on the intersection is

$$
\min_{\operatorname{rank}(Z)\le R}
\left\|D_t^{1/2}\bigl(H[T,J]-Z\bigr)D_v^{1/2}\right\|_F^2.
$$

In exact arithmetic the truncated SVD solves this problem in the weighted
coordinates. The implementation uses only resolved singular values and computes

$$
\begin{aligned}
X &= D_t^{1/2} H[T,J] D_v^{1/2}=U\Sigma V^H, \\
L &= D_v^{1/2}V_R\Sigma_R^{-1}\in\mathbb C^{K\times R}.
\end{aligned}
$$

Extending those directions to the original ADC rows gives

$$
Q_{32}=\operatorname{round}_{\mathrm{ComplexF32}}\!\left(H[:,J]L\right)
\in\mathbb C^{N\times R}.
$$

The rounding is entrywise. In exact arithmetic before rounding,
$D_t^{1/2}H[T,J]L=U_R$ has orthonormal columns. After
rounding, $B=D_t^{1/2}Q_{32}[T,:]$ can lose that orthogonality. Recomputing
the pseudoinverse of $B$ accounts for the actual calibration rows. For all
masked voxels the weighted least-squares problem and solution are

$$
\begin{gathered}
\min_Y\left\|BY-D_t^{1/2}H[T,:]\right\|_F^2,\\
M_R=B^\dagger D_t^{1/2},\qquad S_{\mathrm{fit}}^H=M_R H[T,:].
\end{gathered}
$$

Here $B$ is $M\times R$, $M_R$ is $R\times M$ and $Y$ is $R\times N_v$.
Ignoring rounding and storage error, the product has the CUR form
$H[:,J]\,(L M_R)\,H[T,:]$. The two small maps connect the selected
columns and rows. In the deployed model, rounding occurs **before**
the spatial fit, so the calibration uses $Q_{32}[T,:]$.

The spatial projection computes $S_{\mathrm{fit}}=H[T,:]^H M_R^H$ in
tiles. The conjugate transpose accounts for the negative phase in this
step. Both small SVDs use FP64 arithmetic. Retained singular values must
exceed $10^{-10}$ times the largest singular value in the corresponding
decomposition. A rank-deficient calibration rules out that rank. The final
$S$ uses `ComplexF32` or [Packed24 storage](/guide/weighted-cur#construction-options).

## What the audit measures

The algorithm refits the calibration at each trial rank. Development uses
`ComplexF32` temporal and spatial values even when final storage will use
Packed24. Adaptive selection
tests ranks in ascending order. Fixed-rank construction tests only the
requested rank. Once a rank passes the development check, the algorithm
computes $Q_{32}$ for every ADC sample, refits the calibration using its
rounded rows and computes $S$ for every masked voxel. The final audit
evaluates the rounded or decoded factors on held-out ADC samples and
voxels. Development and audit have disjoint row and voxel sets, both
excluded from the intersection. Their rows exclude readout endpoints,
which remain eligible for the intersection.

Let $b$ and $r$ denote the mean of
$|H_{uv}-(Q_{32}S^H)_{uv}|^2$ outside and inside the ROI, respectively,
averaging over sampled voxels and weighting rows by their stratum masses.
Since $|H_{uv}|=1$, the relative RMS errors are

$$
e_{\mathrm{mask}}=\sqrt{(1-p)b+pr},\qquad
e_{\mathrm{ROI}}=\sqrt r.
$$

Both must be at most `epsilon_H`. The mask score uses the actual ROI
fraction $p$ even when the fit adds mass $\lambda_O$. These are errors
in a complex modulation, so both amplitude and phase discrepancies
contribute. The two scores share the sampled ROI entries. The audit is
held out from rank selection. Endpoint and tail checks are
[separate diagnostics](/guide/weighted-cur#interpret-the-report).

## Work and precision

The cross evaluates $MK$ phase entries. Full temporal and spatial projection
evaluate $NK+N_vM$ entries in tiles, with additional work for development
and audit panels. The completed factors contain $(N+N_v)R$ complex entries.
The [encoding error](/theory/low-rank#from-h-error-to-encoding-and-reconstruction-error)
also depends on receive sensitivity, data weights and NFFT accuracy.

For a related analysis of numerical stability in generalized Nyström
approximation, see Nakatsukasa [[32]](/references#ref-32). The physical
strata, refit with rounded temporal factors and two-region audit described
above are specific to this MRI implementation.
