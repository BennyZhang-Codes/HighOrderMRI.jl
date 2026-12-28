# Expanded encoding model

For standard forward encoding (`kspha_dt=nothing`), both operators model the
same MR signal. `HighOrderExplicitOp` evaluates the full phase at each voxel
and sample. `HighOrderLowRankOp` uses an NFFT for Fourier encoding and a
low-rank approximation for the residual modulation. Both NFFT interpolation
and rank truncation contribute to the approximation error.

To prepare inputs, see the [signal model](#signal-model), [array layout](#array-layout)
and [complete CPU example](#minimal-cpu-example). The
[Fourier/residual split](#2d-and-3d-fourier-residual-separation) determines
which terms enter the [low-rank approximation](/theory/low-rank).

See [Symbols and notation](/theory/symbols) for definitions. When comparing
operators, use the same phase sign, spatial coordinates, solid-harmonic
normalization, vector ordering and operator normalization.

## Signal model

Let $m(\mathbf r)$ denote the complex transverse magnetization at physical location $\mathbf r=(x,y,z)^T$, and let $C_c(\mathbf r)$ denote the receive sensitivity of coil $c$. For encoding profile or interleave $i$, the receive signal is represented as

$$
y_{i,c}(t)
=
\int_{\Omega}
m(\mathbf r)C_c(\mathbf r)
\exp\!\left[\mathrm{i}2\pi\Phi_i(\mathbf r,t)\right]
\,\mathrm{d}\mathbf r
+
\epsilon_{i,c}(t),
$$

All profiles encode the same unknown image $m(\mathbf r)$ with fixed
coil sensitivities. The model assumes that the object and maps remain
registered across readouts. It has no separate term for motion, relaxation
during the readout or shot-dependent image changes. The phase
$\Phi_i(\mathbf r,t)$ is the accumulated encoding phase in cycles. This
expanded signal model accounts for higher-order fields that vary in space
and time. [[1]](/references#ref-1)

Take $t=0$ at the static phase reference of the unknown image. For an
instantaneous dynamic field coefficient $a_{\ell,i}(t)$, define the
accumulated coefficient relative to its integration origin $t_{\mathrm{ref}}$

$$
k_{\ell,i}(t)
=
\int_{t_{\mathrm{ref}}}^{t}
a_{\ell,i}(\tau)\,\mathrm{d}\tau.
$$

If $a_{\ell,i}$ is in Hz per basis unit, $k_{\ell,i}$ is in cycles per
basis unit. Each column of `kspha` gives the integrated coefficients for one
ADC sample. The field camera can sample at a different rate. For example,
integrate the instantaneous coefficients on the field camera’s time grid
and interpolate the accumulated coefficients to the ADC times. If the
field record begins after $t_{\mathrm{ref}}$, include the phase accumulated
before recording began.

The operators use `times` directly to calculate the static off-resonance
phase. Use seconds for a field map in Hz. See [ADC timing in EPI](/guide/field-preprocessing#adc-timing-in-epi)
for the distinction between the phase reference and the start of the field record.

Each of the $N_{\mathrm{ro}}$ readouts contains $N_t$ ADC samples
(`nDyn` and `nSam`, respectively). The first-order vector $\mathbf k_i(t)$
contains the $x$, $y$ and $z$ coefficients. The higher-order terms occupy
rows $\mathcal H=\{5,\ldots,nTerm\}$.

Separating the spatially uniform term, full first-order phase, static off-resonance, and higher-order terms gives

$$
\begin{aligned}
\Phi_i(\mathbf r,t)
&= k_{0,i}(t) +t\,\Delta f_0(\mathbf r) +\mathbf k_i(t)^T\mathbf r \\
&\quad +\sum_{\ell\in\mathcal H} k_{\ell,i}(t)b_\ell(\mathbf r)
+\phi_{\mathrm{con},i}(\mathbf r,t).
\end{aligned}
$$

Here $k_{0,i}(t)$ is the zeroth-order accumulated phase, $\Delta f_0(\mathbf r)$ is the static off-resonance map, $\mathbf k_i(t)$ contains the first-order spatial coefficients, and $b_\ell(\mathbf r)$ is a real solid-harmonic basis function. The residual set $\mathcal R$ depends on whether the reconstruction is two- or three-dimensional, as specified below.

HighOrderMRI uses the positive forward-phase convention

$$
\exp\!\left(+\mathrm{i}2\pi\Phi_i(\mathbf r,t)\right).
$$

Express each term in $\Phi_i$ in cycles. If the field camera reports phase
in radians, divide by $2\pi$.

## Optional concomitant phase

The `concomitant` keyword supplies four additional time-integrated coefficients,

$$
\phi_{\mathrm{con},i}(\mathbf r,t)=c_{1,i}(t)z^2+c_{2,i}(t)(x^2+y^2)
+c_{3,i}(t)xz+c_{4,i}(t)yz.
$$

The four rows correspond to `z²`, `x²+y²`, `xz` and `yz`, in that order.
Use `(4,nSam)` for `HighOrderExplicitOp` or a single LowRank readout and
`(4,nSam,nDyn)` for multiple LowRank readouts. Express coordinates in metres
using the same axes and origin as the coefficients.

Each column gives the accumulated coefficients for one ADC sample in
cycles/m². Divide values in rad/m² by $2\pi$. The operator adds this phase
to $\Phi_i$ and includes it in the residual matrix $H_i$ below. It neither
derives the coefficients from gradients nor multiplies them by `times`.
With `concomitant=nothing`, $\phi_{\mathrm{con},i}=0$.

The operator appends these four rows **after** applying `recon_terms` to the
9 or 16 rows of `kspha`. To omit them, set `concomitant=nothing`. The explicit
`kspha_dt` delay-estimation path ignores `concomitant`.

::: warning Check the field calibration before adding concomitant phase
The spatial bases overlap. The $xz$ and $yz$ terms coincide with rows 8
and 6 of `kspha`, and row 7 is $2z^2-(x^2+y^2)$. If a field-camera fit
already includes the concomitant $xz$ contribution, adding that same
contribution in row 3 of `concomitant` doubles its phase. Check which
physical contributions the fit or GIRF prediction includes. Supply only
the missing contribution, retaining any unrelated field on the same basis.
:::

## Discrete dynamic formulation

Let $t_{ji}$ be the time of sample $j$ in readout $i$. At masked voxel
$v$, the image value is $m_v$ and the receive sensitivity of coil $c$ is
$C_{vc}$. Evaluating the continuous phase at these positions and times gives

$$
\begin{aligned}
\Phi_{jiv} &= \Phi_i(\mathbf r_v,t_{ji}) \\
&= k_{0,ji} +t_{ji}\Delta f_{0,v}+\mathbf k_{ji}^T\mathbf r_v \\
&\quad +\sum_{\ell\in\mathcal H} k_{\ell,ji} b_{\ell,v}
+\phi_{\mathrm{con},i}(\mathbf r_v,t_{ji}).
\end{aligned}
$$

The measured sample is the predicted signal plus noise $\varepsilon_{jic}$.

$$
y_{jic} =
\frac{1}{\sqrt{N_v}}
\sum_{v=1}^{N_v} m_v C_{vc}
\exp(\mathrm{i}2\pi\Phi_{jiv}) + \varepsilon_{jic}.
$$

Both the forward and adjoint operators use the numerical normalization
$1/\sqrt{N_v}$, where $N_v= \operatorname{count}(\mathtt{mask})$. This
factor does not represent a voxel volume. The public image vector has
length `prod(grid.matrixSize)`. The forward operator ignores values
outside the mask, and the adjoint returns zeros there.

For each voxel in the mask, the adjoint reverses the phase sign,
conjugates the coil sensitivities and sums over all coils and readouts.

$$
(A^H\mathbf y)_v
=
\frac{1}{\sqrt{N_v}}
\sum_{i=1}^{N_{\mathrm{ro}}}\sum_{c=1}^{N_c}\sum_{j=1}^{N_t}
\overline{C_{vc}}\,
\exp(-\mathrm{i}2\pi\Phi_{jiv})\,y_{jic}.
$$

This backprojection gives an image. Recovering the object from the data generally requires solving an inverse problem.

For one dynamic and the masked voxels, the explicit phase can be written as

```julia
fieldmap_masked = vec(fieldmap)[vec(mask)]
phase = fieldmap_masked .* transpose(times) .+ bf * kspha
```

where `times` is a vector for this single profile, `bf` has shape `(nVox,nTerm)`, and its first column is identically one. Thus, the spatially uniform dynamic term is included once through the first coefficient row of `kspha`. Optional concomitant basis columns and coefficient rows are appended before evaluating the same product.

## Matrix formulation

Let $\mathcal I$ denote the active Fourier axes ($x,y$ in 2D and $x,y,z$
in 3D). The residual rows are $\mathcal R=\{4\}\cup\mathcal H$ in 2D
and $\mathcal R=\mathcal H$ in 3D. This counts the $z$ term once in
either case.

For dynamic $i$, define the zeroth-order temporal modulation

$$
D_{0,i}(j,j)
=
\exp\!\left(\mathrm{i}2\pi k_{0,ji}\right),
$$

the first-order Fourier matrix

$$
F_i(j,v)
=
\exp\!\left(\mathrm{i}2\pi\sum_{a\in\mathcal I}k_{a,ji}r_{a,v}\right),
$$

and the residual phase matrix

$$
H_i(j,v)
=
\exp\!\left\{
\mathrm{i}2\pi\left[
t_{ji}\Delta f_{0,v}
+\sum_{\ell\in\mathcal R}
k_{\ell,ji}b_{\ell,v}
+\phi_{\mathrm{con},i}(\mathbf r_v,t_{ji})
\right]
\right\}.
$$

With $D_{0,i}\in\mathbb C^{N_t\times N_t}$ and $F_i,H_i\in\mathbb C^{N_t\times N_v}$, the single-dynamic spatial encoding matrix is

$$
E_i
=
D_{0,i}\left(F_i\odot H_i\right),
$$

where $\odot$ denotes the Hadamard product. For coil $c$,

$$
\mathbf y_{i,c}
=
\frac{1}{\sqrt{N_v}}
E_i C_c\mathbf m_{\mathrm{mask}}
+
\boldsymbol\varepsilon_{i,c},
$$

where $C_c=\operatorname{diag}(C_{1c},\ldots,C_{N_vc})$ and
$\mathbf m_{\mathrm{mask}}$ contains the $N_v$ entries of the full-grid
image `x = vec(image)` selected by `vec(mask)`.

This factorization provides the common mathematical reference for the explicit and low-rank implementations.

## Explicit implementation

The [Explicit implementations](/guide/explicit#method-overview) evaluate
the complete phase model directly, without a low-rank approximation.

`implementation=:array` selects array-based evaluation on CPU or CUDA arrays. Sample-voxel phase blocks are evaluated explicitly, with `nBlock` controlling the temporary-memory/runtime trade-off.

`implementation=:kernel` evaluates the same model with host-vector/direct kernels or resident cuBLAS backends. Legacy multi-GPU execution partitions masked voxels; resident backends partition samples. Blocked and cached representations retain the complete phase model, including supplied concomitant terms. Data placement and finite-precision reduction order change; the encoding equation does not.

Stacking readouts within coils gives the full forward prediction $Ax$.
The [reconstruction wrapper](/guide/reconstruction) applies the data
weights and calls the selected solver. Explicit evaluation avoids
low-rank truncation but still incurs floating-point error.


## Low-rank factorization

`HighOrderLowRankOp` retains $D_{0,i}$ and the first-order Fourier encoding while approximating only the residual matrix $H_i$. This separation is related to singular-vector representations previously used to accelerate higher-order MRI reconstruction and to subsequent expanded-model reconstructions such as MaxGIRF. [[2]](/references#ref-2) [[3]](/references#ref-3)

The default Incremental Shared method and the Per-readout method
start from a local factorization for each training readout,

$$
H_i
\approx
U_{i,L}\widetilde V_i^H,
$$

where the local factors are obtained using a matrix-free randomized SVD. The randomized range-finding step follows standard randomized matrix-decomposition methods. [[4]](/references#ref-4)

With the default `method=:incremental_shared`, the retained spatial factors are compressed incrementally into a shared basis. Denote the completed incremental basis by $S^{(0)}\in\mathbb C^{N_v\times R_0}$ and the saved coefficient blocks by $\bar C_i\in\mathbb C^{R_0\times L}$:

$$
\widetilde V_i
\approx
S^{(0)}\bar C_i,
$$

which yields

$$
H_i
\approx
\widehat q_i^{(0)}(S^{(0)})^H,
\qquad
\widehat q_i^{(0)}
=
U_{i,L}\bar C_i^H.
$$

These equations describe the default incremental path. With
`shared_fit_samples`, the builder [refits the temporal coefficients](/theory/low-rank#sampled-construction-and-coefficient-refitting)
for all ADC samples on the trained basis. Either path allows
[optional final recompression](/theory/low-rank#optional-final-global-recompression)
before temporal phase folding. Choose a nonnegative `global_basis_tol` or
a fixed `global_basis_rank` to enable it. By default both are `nothing` and
the incremental factors are retained.

[Direct Shared](/guide/direct-shared) builds a shared basis directly from
residual phase samples. It bypasses this local rSVD and incremental merge.
All shared methods use $H_i\approx\widehat q_i S^H$ for their final factors.

The stored sample-domain coefficient matrix is

$$
q_i(j,r)=\frac{1}{\sqrt{N_v}}
\exp(\mathrm{i}2\pi k_{0,ji})\,c_{\mathrm{ctr},ji}\,\widehat q_i(j,r).
$$

Here $c_{\mathrm{ctr}}$ is the parity-dependent correction defined [below](#nfft-sign-and-centring); it is one when `nfft_center_correction=false`. The first-order Fourier phase remains in the NFFT. Forward multiplication uses $q_i$ and the conjugated spatial basis, while the adjoint uses their conjugates in reverse order.

On the default incremental path, for an earlier profile, $\bar C_i$ generally differs from $(S^{(0)})^H\widetilde V_i$: earlier coefficient blocks are zero-padded when the basis grows, rather than reprojected. This statement refers to the incremental representation before optional final recompression.

`method=:per_readout` instead retains each profile's local factors. It approximates each readout separately and supports neither form of global recompression. The physical field terms are unchanged. The complete derivation and parameter meanings are given in [Low-rank shared subspace](/theory/low-rank) and the [LowRank API](/reference/highorderlowrankop).

## Solid-harmonic basis order

Julia uses one-based rows in `kspha`. The operator-supported terms through third order are:

| Julia row | Order | Spatial basis |
|---:|---:|---|
| 1 | 0 | $1$ |
| 2 | 1 | $x$ |
| 3 | 1 | $y$ |
| 4 | 1 | $z$ |
| 5 | 2 | $xy$ |
| 6 | 2 | $zy$ |
| 7 | 2 | $3z^2-(x^2+y^2+z^2)$ |
| 8 | 2 | $xz$ |
| 9 | 2 | $x^2-y^2$ |
| 10 | 3 | $3yx^2-y^3$ |
| 11 | 3 | $xyz$ |
| 12 | 3 | $[5z^2-(x^2+y^2+z^2)]y$ |
| 13 | 3 | $5z^3-3z(x^2+y^2+z^2)$ |
| 14 | 3 | $[5z^2-(x^2+y^2+z^2)]x$ |
| 15 | 3 | $x^2z-y^2z$ |
| 16 | 3 | $x^3-3xy^2$ |

These are the unnormalized real polynomial basis functions implemented by `basisfunc_spha`; they should not be interpreted as normalized spherical harmonics. Coefficients defined for a different normalization or coordinate system require an explicit conversion. When coordinates are expressed in metres, typical accumulated-coefficient units are cycles, cycles/m, cycles/m², and cycles/m³ for orders zero through three.

`basisfunc_spha` contains additional higher-order polynomial terms, whereas the current high-order encoding constructors accept 9 or 16 terms, corresponding to second- or third-order encoding, respectively.

## 2D and 3D Fourier-residual separation

The grid dimension `nZ` determines which first-order terms enter the NFFT.

- **3D (`nZ > 1`)** uses rows 2–4 ($x$, $y$, $z$) for the NFFT trajectory,
  leaving $\mathcal R=\{5,\ldots,nTerm\}$.
- **2D (`nZ == 1`)** uses rows 2–3 ($x$, $y$) for the NFFT trajectory,
  leaving $\mathcal R=\{4,\ldots,nTerm\}$. Row 4 contributes $k_z(t)z$
  to the residual phase. This term vanishes on the default centred slice
  ($z=0$). For an offset slice, express `grid.z` and the coefficients in
  the same frame. The NFFT remains two-dimensional.

Both operators apply the zeroth-order phase once, through $D_{0,i}$ or
the equivalent temporal modulation in `q`. This phase is separate from
the Fourier trajectory and $H_i$.

## NFFT sign and centring

AbstractNFFTs uses a negative Fourier exponent on an integer-centred grid, whereas the explicit HighOrderMRI convention uses the positive physical phase defined above. For active axis $a$, the NFFT node is therefore

$$
\xi_{a,ji}
=
-k_{a,ji}\Delta_a.
$$

The physical voxel spacing $\Delta_a$ is applied independently along each active axis; use of one common spacing is incorrect for an anisotropic grid.

For the default untransformed Cartesian grid, `Grid` places voxel centres at

$$
r_a[n]
=
\left[n-\frac{N_a+1}{2}\right]\Delta_a,
\qquad
n=1,\ldots,N_a.
$$

For odd $N_a$, the physical and integer-centred NFFT grids have the same centre. For even $N_a$, the physical voxel centres are shifted by half a voxel. With $\xi_a=-k_a\Delta_a$, the low-rank implementation incorporates the corresponding temporal correction

$$
c_{\mathrm{ctr},a}(j,i)
=
\exp\!\left[\mathrm{i}2\pi\left(-\frac{1}{2}\xi_{a,ji}\right)\right]
=
\exp\!\left(\mathrm{i}\pi k_{a,ji}\Delta_a\right)
$$

for each even active axis; no correction is required for odd axes. The total centre correction is the product over active axes. This convention is enabled by default (`nfft_center_correction=true`). Turning it off removes this parity correction; it does not select a different forward phase sign or disable zeroth-order phase.

### Coordinate scope

The explicit operators evaluate the supplied `grid.x`, `grid.y`, and `grid.z` coordinates directly. LowRank evaluates its residual basis at those coordinates, but constructs its Fourier nodes from `kspha`, the axis spacings, and `MatrixSize`. It does not infer an active-axis permutation, reversal, translation, or rotation from edited coordinate vectors.

For the Fourier/residual equivalence above, use the default centred Cartesian
coordinates on the active NFFT axes. A `Grid` change such as `exchange_xy`,
`reverse_x` or an in-plane offset does not update the LowRank Fourier encoding.
See [Coordinate systems and encoding phase](/theory/coordinate-systems) for
the rotation, the phase from translation and a check on an oblique slice.
In 2D, a nonzero `grid.z` remains in the residual model as described above.

## Array layout

| Quantity | Explicit operators | Low-rank operator |
|---|---|---|
| `kspha` | `(nTerm,nSam)` | `(nTerm,nSam,nDyn)` |
| `times` | `(nSam,)` | `(nSam,nDyn)` |
| image vector | `(prod(grid.matrixSize),)` | same unknown image for all profiles |
| `fieldmap` | `(nX,nY[,nZ])` | same |
| `csm` | `(nX,nY[,nZ],nCha)` | same |
| `mask` | `(nX,nY[,nZ])` | same |
| logical output | `(nSam,nCha)` | `(nSam,nDyn,nCha)` |

The single-profile LowRank overload also accepts `(nTerm,nSam)` and
`(nSam,)`, adding a length-one profile dimension internally. This does
not change the coil ordering. Supply a separate `k_nominal` as
`(3,nSam,nDyn)` for LowRank, including `(3,nSam,1)` for this overload.
Explicit takes `(3,nSam)`.

Julia column-major vectorization makes samples the fastest-changing index, followed by profiles and then channels. Thus the one-based vector index for $y_{jic}$ is

$$
j+(i-1)N_t+(c-1)N_tN_{\mathrm{ro}}.
$$

Vectorize the logical output with `vec`, and pass `vec(image)` to an encoding operator. The same convention is summarized in the [unified symbol table](/theory/symbols#implementation-array-names).

## Selecting field orders

`recon_terms` is a binary string:

- 9 terms: three digits for zeroth, first, and second order;
- 16 terms: four digits for zeroth through third order.

With `recon_terms=nothing`, all supported orders are selected (`"111"` or `"1111"`). A zero in the zeroth-, second-, or third-order position zeros the corresponding coefficient rows. A zero in the first-order position replaces all of rows 2-4 with `k_nominal`; it does not set the trajectory to zero. The default `k_nominal` is the supplied `kspha[2:4,...]`, so a different nominal trajectory must be supplied for that replacement to change those rows.

This flag does not disable the `fieldmap * times` contribution, and optional concomitant terms are appended after order selection. `prep_kspha` copies the input before applying this selection, so the caller's `kspha` is not modified.

## Minimal CPU example

This example evaluates the forward equation and its adjoint for one profile. All lengths are in metres, `times` is in seconds, and the coefficient rows use cycles per corresponding basis unit.

```julia
using HighOrderMRI, LinearAlgebra

T = Float64
nX, nY, nSam = 6, 5, 8
grid = Grid(nX, nY, 1, T(0.002), T(0.003), T(0.004))
times = collect(range(zero(T), T(0.002); length=nSam))
kspha = zeros(T, 9, nSam)
kspha[1, :] .= T(0.05)                         # cycles
kspha[2, :] .= range(T(-35), T(35); length=nSam) # cycles/m
kspha[3, :] .= T(12)                           # cycles/m
kspha[5, :] .= range(T(-40), T(40); length=nSam) # cycles/m²
fieldmap = fill(T(15), nX, nY)                  # Hz
csm = ones(Complex{T}, nX, nY, 1)
mask = trues(nX, nY)
mask[1, 1] = false

op = HighOrderExplicitOp(grid, kspha, times;
    fieldmap, csm, mask, arrayType=Array, nBlock=2)
image = ones(Complex{T}, nX, nY)
y = op * vec(image)
backprojection = reshape(adjoint(op) * y, nX, nY)
@assert length(y) == nSam
@assert iszero(backprojection[1, 1])
```

The explicit CPU operator makes every phase term visible without choosing a low-rank truncation. For LowRank setup and multi-profile or multi-GPU configuration, continue with the [LowRank API](/reference/highorderlowrankop) and [multi-GPU guide](/guide/multi-gpu). Use [Reconstruction workflow](/guide/reconstruction) to solve for an image from measured data rather than applying only the adjoint.
