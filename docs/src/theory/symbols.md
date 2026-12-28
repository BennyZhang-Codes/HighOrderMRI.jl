# Symbols and notation

This page maps the mathematical notation to the arrays used by HighOrderMRI. Use it alongside the [encoding model](/theory/encoding-model) for physical phase conventions and the [low-rank derivation](/theory/low-rank) for the algorithm. Unless a page explicitly states a local convention, the same symbol has the same meaning throughout the documentation.

$M^H$ denotes the conjugate transpose, and $M^\dagger$ the Moore-Penrose
pseudoinverse. $\|M\|_F$ is the Frobenius norm, $\|M\|_2$ the matrix
spectral norm, and $\|x\|_2$ the Euclidean vector norm. The Frobenius inner
product is $\langle M_1,M_2\rangle_F=\operatorname{tr}(M_1^HM_2)$.

NFFT and NUFFT both denote a nonuniform fast Fourier transform. The
[encoding model](/theory/encoding-model#nfft-sign-and-centring) gives the
node convention. The [execution guide](/guide/accelerated-nufft) describes
the GPU implementations.

The readouts indexed by $i$ encode one unknown image. Incremental Shared
uses superscript $(0)$ and rank $R_0$ before optional recompression. The
final shared rank is $R$. In $H\approx QS^H$, $Q$ is the final temporal
factor. The local randomized range $Q_i$ and the default Direct Shared
Global policy's spatial snapshot parent $Q_0$ have different roles.

## Indices and sizes

| Symbol | Meaning |
| --- | --- |
| $i$ | Readout (encoding profile): dynamic, interleave, shot, or repeated encoding of the same unknown image |
| $j$ | ADC sample index within dynamic $i$ |
| $u=j+(i-1)N_t$ | Stacked ADC row, with samples varying fastest within each readout |
| $v$ | Masked reconstruction-voxel index |
| $c$ | Receive-coil index |
| $\ell$ | Solid-harmonic basis-term index |
| $r$ | Shared-mode index; $q_r$ and $s_r$ are columns of the stacked temporal matrix and spatial basis |
| $N_t$ | Number of ADC samples per readout (`nSam`) |
| $N_{\mathrm{ro}}$ | Number of readouts (`nDyn`) |
| $N=N_tN_{\mathrm{ro}}$ | Total actual time rows in the stacked residual matrix |
| $N_v$ | Number of voxels inside the reconstruction mask, `count(mask)` |
| $a$ | Spatial-axis index, x/y/z; distinct from readout $i$ |
| $N_a$ | Number of grid points along spatial axis $a$ |
| $N_{\mathrm{grid}}$ | Full image-grid size, `prod(grid.matrixSize)`; includes masked-out voxels |
| $N_c$ | Number of receive channels after any coil compression |
| $L$ | Retained local per-profile rank (`L_rank`) |
| $p$ | Additional sketch directions (`rsvd_oversample`); sketch width is $L+p$ |
| $R_0$ | Completed incremental shared rank before optional global recompression |
| $R$ | Final shared rank, `size(op.basis, 2)` for shared methods. Incremental Shared has $R=R_0$ when recompression is disabled. |

## Physical and image-domain quantities

| Symbol | Meaning | Typical units / dimensions |
| --- | --- | --- |
| $\mathbf r=(x,y,z)^T$ | Physical voxel coordinate | m when the grid is specified in metres |
| $\mathbf r_v$ | Coordinate of masked voxel $v$ | m |
| $x$, $\mathbf m_{\mathrm{mask}}$ | Vectorized full image and its restriction to the mask | $N_{\mathrm{grid}}$ and $N_v$ entries |
| $m(\mathbf r)$, $m_v$ | Complex transverse magnetization / masked image value; shared by all profiles | arbitrary signal units |
| $C_c(\mathbf r)$, $C_{vc}$ | Receive sensitivity of coil $c$ | complex relative sensitivity |
| $\Delta f_0(\mathbf r)$, $\Delta f_{0,v}$ | Static off-resonance map | Hz when time is in s |
| $b_\ell(\mathbf r)$, $b_{\ell,v}$ | Real solid-harmonic spatial basis function | depends on harmonic order and coordinate units |
| $\Delta_a$ | Physical voxel spacing along axis $a$ | m or another consistently used length unit |

## Dynamic field and phase quantities

| Symbol | Meaning | Typical units |
| --- | --- | --- |
| $a_{\ell,i}(t)$ | Instantaneous coefficient of solid-harmonic term $\ell$ | Hz per basis unit |
| $k_{\ell,i}(t)$ | Time-integrated coefficient $\int a_{\ell,i}(\tau)\mathrm{d}\tau$ | cycles per basis unit |
| $k_{0,ji}$ | Zeroth-order spatially uniform accumulated phase | cycles |
| $\mathbf k_{ji}$ | First-order accumulated coefficients along x/y/z; Fourier encoding uses the active subset | reciprocal physical length |
| $\mathcal I$ | Active Fourier axes: x/y for `nZ == 1`, x/y/z otherwise | axis set |
| $\mathcal H$ | Modeled higher-order solid-harmonic rows, 5 through `nTerm` | row set |
| $\mathcal R$ | Residual rows: $\mathcal H$ in 3D; $\{4\}\cup\mathcal H$ in 2D | row set |
| $\phi_{\mathrm{con},i}$ | Additional accumulated concomitant phase | cycles |
| $\Phi_i(\mathbf r,t)$, $\Phi_{jiv}=\Phi_i(\mathbf r_v,t_{ji})$ | Total accumulated encoding phase before multiplication by $2\pi$ | cycles |
| $t_{ji}$ | ADC sampling time of sample $j$ in dynamic $i$ | s when $\Delta f_0$ is in Hz |
| $\xi_{a,ji}$ | NFFT node $-k_{a,ji}\Delta_a$ for active axis $a$ | dimensionless |
| $d_{0,ji}$ | Zeroth-order modulation $\exp(\mathrm{i}2\pi k_{0,ji})$ | complex unit modulus |
| $c_{\mathrm{ctr},ji}$ | Parity-dependent NFFT centre correction, or one when disabled | complex unit modulus |

Store the accumulated coefficients $k_{\ell,i}(t)$ in `kspha`, with one
column per ADC sample in each readout. Row 1 holds $k_0$, rows 2–4
hold $k_x,k_y,k_z$, and each higher-order index $\ell$ is the Julia row
number. [Metadata labels](/reference/grid-basis) start at `h0`, so `h4`
denotes the $xy$ term in row 5.

Integrate instantaneous field
coefficients before calling the constructor. If the field camera supplies
phase in radians, divide by $2\pi$ to obtain cycles.

The first-order phase includes all three spatial axes. The NFFT uses
the axes in $\mathcal I$. In 2D, the $z$ term enters the residual through
$\mathcal R$. See [coordinate scope](/theory/encoding-model#coordinate-scope)
for the Cartesian grid conventions.

## Encoding matrices and operators

| Symbol | Meaning | Dimensions |
| --- | --- | --- |
| $D_{0,i}$ | Diagonal zeroth-order temporal modulation | $N_t\times N_t$ |
| $F_i$ | First-order Fourier encoding matrix | $N_t\times N_v$ |
| $\mathcal F$ | First-order Fourier/NFFT encoding stacked over readouts, with full-grid embedding of masked inputs | sample space $\leftarrow$ image grid |
| $H_i$ | Residual phase matrix containing static off-resonance and non-NFFT field terms | $N_t\times N_v$ |
| $H$ | Residual phase blocks $H_i$ stacked with samples fastest, $\lVert H\rVert_F^2=NN_v$ | $N\times N_v$ |
| $E_i$ | Complete single-dynamic spatial encoding matrix, excluding coil multiplication and the symmetric normalization | $N_t\times N_v$ |
| $C_c$ | Diagonal matrix of masked receive sensitivities for coil $c$ | $N_v\times N_v$ |
| $\mathbf c_c$ | Full-grid sensitivity vector for coil $c$ in elementwise products | $N_{\mathrm{grid}}$ |
| $A_c$ | Encoding operator for coil $c$, including mask support and normalization | $N\times N_{\mathrm{grid}}$ |
| $A$ | Multi-coil encoding operator, with profile blocks stacked within each coil | $(NN_c)\times N_{\mathrm{grid}}$ |
| $W$ | Diagonal operator of raw reconstruction weights, repeated over coils by `recon_HOOp` | $(NN_c)\times(NN_c)$ |
| $W_c$ | Coil $c$'s diagonal block of $W$; identical across coils in `recon_HOOp` | $N\times N$ |
| $D=W^H W$ | Nonnegative diagonal normal weights, with entries $\lvert w\rvert^2$ for raw weight $w$ | same as $W$ |

The weighted normal operator is written

$$
A^H W^H W A.
$$

$H$ contains only the positive-sign, unit-modulus residual phase. It excludes
Fourier terms on the active axes, zeroth-order phase, NFFT centre correction,
coil sensitivities, weights and $1/\sqrt{N_v}$ normalization. The raw field
features are real and their temporal/spatial products are in cycles.

For real non-negative square-root density weights, $W^H W=W^2$. For complex raw weights use $W^H W$, whose diagonal is `abs2.(weight)`.

Pass one raw multiplier per sample to `recon_HOOp`. It repeats the
multipliers across coils and applies them to both data and predictions.
The [optimized normal operators](/guide/reconstruction#density-weighting)
take `abs2.(weight)`. When forming the standard single-device LowRank
normal directly, supply a weighting operator for all samples and coils.
The [resident Explicit helper](/reference/explicit-cuda#weighted-normal)
`explicit_gpu_normal` takes raw multipliers. The data normal excludes the
solver's regularization term.


## Low-rank quantities

The local rSVD sketch width is $L_{\mathrm{sk}}=L+p\leq\min(N_t,N_v)$; $\ell$ is reserved for the solid-harmonic row index. $B_i$ below is $H_i^H Q_i$, the projected **adjoint** matrix.

| Symbol | Meaning | Dimensions |
| --- | --- | --- |
| $\Omega_i$ | Random test matrix used by rSVD | $N_v\times L_{\mathrm{sk}}$ |
| $Y_i=H_i\Omega_i$ | Randomized range sketch | $N_t\times L_{\mathrm{sk}}$ |
| $Q_i$ | Thin QR factor whose column space contains the sketch range | $N_t\times L_{\mathrm{sk}}$ |
| $Q_i^{\mathrm{add}}$ | Appended residual modes, equal to $S_{i,\mathrm{new}}$; distinct from the range basis $Q_i$ | $N_v\times r_i$ |
| $B_i=H_i^H Q_i$ | Projected adjoint matrix | $N_v\times L_{\mathrm{sk}}$ |
| $U_{i,L}$ | Retained local sample-domain factor | $N_t\times L$ |
| $\widetilde V_i=V_{i,L}\Sigma_{i,L}$ | Retained projected spatial factor; equals $H_i^HU_{i,L}$ in exact arithmetic | $N_v\times L$ |
| $Z_i$ | Spatial-factor residual after projection onto the existing shared basis | $N_v\times L$ |
| $Z_i^{\mathrm{svd}}$ | Right rotation from the local projected SVD/Gram eigensystem | $L_{\mathrm{sk}}\times L_{\mathrm{sk}}$ |
| $S_i$ | Spatial basis of Incremental Shared after readout $i$; $R_i$ here is its column count | $N_v\times R_i$ |
| $C_i^{\mathrm{ins}}$ | Incremental coefficient block at insertion | $R_i\times L$ |
| $S^{(0)}=S_{N_{\mathrm{ro}}}$ | Completed incremental shared basis with all readouts used for training | $N_v\times R_0$ |
| $\bar C_i$ | Saved incremental coefficient block, zero-padded to rank $R_0$ | $R_0\times L$ |
| $\widehat q_i^{(0)}=U_{i,L}\bar C_i^H$ | Default unscaled temporal factor before optional refitting or recompression | $N_t\times R_0$ |
| $Q=\widehat q$ | Stacked pure temporal factor in $H\approx QS^H$ before phase folding | $N\times R$ |
| $S$ | Final shared spatial factor on masked voxels. Orthogonality depends on construction and weighting. | $N_v\times R$ |
| $s_r^{\uparrow}$ | Column $r$ of $S$ extended by zeros outside the mask for full-grid operator formulas | $N_{\mathrm{grid}}$ |
| $\widehat q_i$ | Final unscaled temporal factor, after optional global recompression | $N_t\times R$ |
| $q_i$ | Stored sample-domain coefficient matrix after zeroth-order phase, NFFT-centre correction, and $1/\sqrt{N_v}$ normalization | $N_t\times R$ |
| $q$ | Stored temporal rows $q_i$ stacked in ADC order (`op.q`) | $N\times R$ |
| $\eta_i$ | Retained local rank-$L$ energy, $\lVert\widetilde V_i\rVert_F^2$ | non-negative scalar |
| $\tau$ | Incremental Shared merge tolerance (`shared_basis_tol`) | dimensionless |
| $\epsilon_g$ | Additional global recompression tolerance (`global_basis_tol`, when supplied) | dimensionless |

The shared projection residual is $Z_i=\widetilde V_i-S_{i-1}C_i^{\mathrm{old}}$, with shape $N_v\times L$. In contrast, $R_i$ is the scalar column count of $S_i$. The local rSVD rotation $Z_i^{\mathrm{svd}}$ is a separate matrix; the superscript distinguishes it from this residual.

For incremental rSVD construction, a central implementation detail is that, for an earlier profile, the saved coefficient block is generally **not** the post-hoc projection of $\widetilde V_i$ onto the completed incremental basis:

$$
\bar C_i\neq (S^{(0)})^H\widetilde V_i.
$$

The incremental shared builder does not retain earlier $\widetilde V_i$ matrices for reprojection when later profiles expand the basis. Its representation is

$$
H_i\approx\widehat q_i^{(0)}(S^{(0)})^H.
$$

With `shared_fit_samples`, an [all-time fit](/theory/low-rank#sampled-construction-and-coefficient-refitting) supplies $\widehat q^{(0)}$ instead. With `shared_readout_count`, $S^{(0)}$ is the basis after the selected readouts only.

Optional final global recompression maps the completed factors to $\widehat q_i,S$ with $R\leq R_0$; without it these factors are unchanged. The final residual model and stored temporal rows are

$$
H_i\approx\widehat q_iS^H,
\qquad
q_i(j,:)=\frac{d_{0,ji}\,c_{\mathrm{ctr},ji}}{\sqrt{N_v}}
\widehat q_i(j,:).
$$

$\tau$ refers to compression of retained local factors. $\epsilon_g$ refers to additional error relative to the already shared representation. Neither is an image-error tolerance. See the [algorithm and error derivation](/theory/low-rank#two-stage-approximation-error).

### Direct Shared Global quantities {#joint-adaptive-low-rank-quantities}

The [snapshot derivation](/theory/joint-adaptive-low-rank) for the
default Global policy uses the same $H$. Its factor-level function returns
the pure coefficients $\widehat q$ under the Julia field name `q`.

| Symbol | Meaning | Dimensions |
| --- | --- | --- |
| $\boldsymbol\alpha_u,\boldsymbol\beta_v$ | Real temporal and spatial residual-phase feature vectors | $d$ entries each |
| $C_\beta$ | Covariance of spatial features over all masked voxels | $d\times d$ |
| $d_{uw}$ | Covariance-based phase pseudometric between time states | cycles |
| $K$ | Actual representative snapshot count in the derivation, `length(report[].indices)`. The report field `K` gives the requested budget. | positive integer |
| $J$ | Number of distinct spatial coefficient-fitting points | positive integer |
| $X$ | Weighted conjugated phase-snapshot matrix | $N_v\times K$ for K actual snapshots |
| $Q_0$ | Numerically orthogonal snapshot parent | $N_v\times r_0$ |
| $r_0$ | Actual retained parent width, limited by cap and numerical resolution | positive integer |
| $P_0=Q_0Q_0^H$ | Orthogonal spatial projector when $Q_0^HQ_0=I$ | $N_v\times N_v$ |
| $M_J$ | Selection matrix for J different fitting voxels | $J\times N_v$ |
| $A_J=M_JQ_0$ | Sampled parent for coefficient recovery | $J\times r_0$ |
| $\gamma_J=\lVert A_J^\dagger\rVert_2$ | Conditional gappy error-amplification factor, distinct from $\kappa(A_J)$ | dimensionless |
| $\widehat q_0$ | All-time gappy coefficients before final rotation | $N\times r_0$ |
| $\widetilde H=\widehat q_0Q_0^H$ | Fitted parent approximation whose spectrum is recompressed | $N\times N_v$ |
| $V_{q,R}$ | Leading right-singular directions of the all-time coefficient matrix | $r_0\times R$ |
| $e_H$ | Relative Frobenius residual of the final pure-phase factors against original H | dimensionless |
| $\epsilon_H$ | User target for original-H global relative Frobenius error | dimensionless |
| $\delta$ | Statistical failure probability in an optional valid certificate; not epsilon_H | dimensionless |

The subscript zero in $Q_0,\widehat q_0$ labels the Direct Shared parent representation.
It does not refer to the spatially uniform physical phase $k_0$.

[Weighted CUR](/theory/weighted-cur) uses $Q_{32}$ for the temporal factor
rounded to `ComplexF32` before folding. In that derivation $M$ and $K$
count selected ADC rows and masked voxels, $X$ is their $M\times K$
weighted intersection and $L$ is a $K\times R$ temporal projection matrix.
Both Weighted CUR and Dual Region apply $\epsilon_H$ separately to sampled
whole-mask and ROI errors.

## Implementation array names

The `q` and `basis` rows describe the logical layout of completed shared
factors, independently of storage format and CPU/GPU placement.

| Julia name | Mathematical role | Explicit shape | Low-rank shape |
| --- | --- | --- | --- |
| `kspha` | $k_{\ell,i}(t_j)$ | `(nTerm,nSam)` | `(nTerm,nSam,nDyn)` |
| `times` | $t_{ji}$ | `(nSam,)` | `(nSam,nDyn)` |
| `fieldmap` | $\Delta f_0(\mathbf r)$ | `(nX,nY[,nZ])` | same |
| `csm` | $C_c(\mathbf r)$ | `(nX,nY[,nZ],nCha)` | same |
| `mask` | Reconstruction mask | `(nX,nY[,nZ])` | same |
| `concomitant` | Four integrated concomitant coefficients | `(4,nSam)` | `(4,nSam,nDyn)` |
| image vector | Full image-grid input | `(prod(grid.matrixSize),)` | same image for all profiles |
| logical output | Samples before `vec` | `(nSam,nCha)` | `(nSam,nDyn,nCha)` |
| `op.q` | Concatenated stored $q_i$ | — | `(nSam*nDyn,R)` |
| `op.basis` | Final spatial factor $S$ on masked voxels | — | `(nVox,R)` |

The single-profile LowRank overload also accepts a coefficient matrix `(nTerm,nSam)` and a time vector `(nSam,)`. For one profile, `concomitant` may be `(4,nSam)`.

With `method=:per_readout`, `q` instead has shape `(nSam*nDyn,L)` and the logical spatial-factor bank has shape `(nVox,L*nDyn)`. Regenerated storage need not materialize this whole bank; see [per-readout storage](/reference/highorderlowrankop#per-readout-parameters).

Julia column-major vectorization makes samples the fastest-changing index, followed by profiles and then receive channels. For a logical output $y_{jic}$, its one-based vector index is

$$
j+(i-1)N_t+(c-1)N=u+(c-1)N.
$$

Use `vec(image)` for the full-grid input and `vec(data)` for output shaped `(nSam,nDyn,nCha)`; masked-out image values do not contribute to the signal.
