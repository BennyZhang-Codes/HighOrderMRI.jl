# Rounded Weighted CUR

Let $A_{u,:}$ and $P_{v,:}$ be the physical residual features of ADC $u$ and
masked voxel $v$. The weighted cross approximates the positive modulation
matrix

$$
H_{uv}=\exp\!\big(2\pi i A_{u,:}P_{v,:}^{\mathsf T}\big).
$$

The shared encoding operator handles the Fourier trajectory, zero-order
fold, grid center correction and normalization after construction. The
trajectory and reconstruction weights are the same for all Direct Shared
policies. [Physical encoding model](/theory/encoding-model)

## Weighted cross and rounded recovery

Take $M$ chronologically stratified ADCs $T$ and $K$ spatial anchors $J$.
The time weight $w_t$ is each eligible time stratum's mass. For a physical ROI
with mask fraction $p$, the total weight assigned to its sampled anchors is
$p+\lambda_O$. The background anchors receive $1-p$. Dividing all spatial
weights by $1+\lambda_O$ yields the normalized mixture of the original mask
and conditional ROI populations. The implementation keeps the common
scale used to reproduce the archived rounded factors.

For `roi_weight` $\lambda_O$ and sampled counts $n_{\mathrm{bg}}$ and
$n_{\mathrm{ROI}}$, each background anchor represents
$(1-p)/n_{\mathrm{bg}}$ and each ROI anchor represents
$(p+\lambda_O)/n_{\mathrm{ROI}}$. The default is $\lambda_O=0.25$.
At $\lambda_O=0$ this is Rounded CUR for the original masked population.
The correction for stratified sampling remains, and the whole-mask and ROI
audits retain their independent acceptance thresholds.

With positive square roots on the weight diagonals,

$$
X = D_t^{1/2} H[T,J] D_v^{1/2}=U\Sigma V^H,
\qquad L=D_v^{1/2}V_r\Sigma_r^{-1}.
$$

The retained cross and calibration singular values must exceed
$10^{-10}$ times the largest value of their respective decomposition.
The temporal factor contains the actual rounded values

$$
Q=\operatorname{ComplexF32}\!\left(H[:,J]L\right).
$$

On the original selected rows form $B=D_t^{1/2}Q[T,:]$. The weight remains in
the least-squares recovery from this rounded factor:

$$
M_r=B^\dagger D_t^{1/2},
\qquad S^H=M_r H[T,:],
\qquad H\approx QS^H.
$$

The factor generator evaluates $H[T,:]^H$ by negative physical phase in
spatial tiles and projects it with $M_r^H$. The sign and conjugate in the
projector therefore agree with the positive phase in $Q$. Both solves use
the small SVD rather than normal equations. Final $S$ is rounded to
ComplexF32 and may be stored in Packed24 with a real scale per mode and group.

## Work and precision

The cross evaluates $MK$ phase entries. Direct extension evaluates about
$N_tK+N_vM$ entries, with additional small development and audit panels.
Only the cross and the finite panels are materialized. Full temporal and
spatial extensions evaluate and project bounded tiles. The completed
factor sizes scale with $(N_t+N_v)r$.

Adaptive selection evaluates actual rounded-Q predictions from independently
recovered coefficients in ascending rank order. The chosen model is frozen
before the actual factor audit. Conditioning, sampled global and ROI relative
complex RMS, and operational endpoint and tail diagnostics are separate
quantities. The held-out accuracy does not establish a worst-case or
reconstruction error bound. [Policy and report](/guide/weighted-cur)

Column–row methods and generalized Nyström approximations provide the
matrix factorization background. The implementation here combines physical
strata with a separate rounded calibration for MRI encoding.
[Mahoney and Drineas](https://doi.org/10.1073/pnas.0803205106) ·
[Nakatsukasa](https://arxiv.org/abs/2009.11392)
