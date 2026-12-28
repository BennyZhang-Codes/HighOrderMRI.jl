<script setup>
import IncrementalSharedFigure from '../.vitepress/theme/IncrementalSharedFigure.vue'
</script>

# Incremental Shared {#shared-low-rank}

Incremental Shared (`method=:incremental_shared`, the default) first
approximates the residual modulation of each readout by randomized SVD
(rSVD). It then combines the retained spatial factors into a shared basis.
An optional final recompression introduces a third approximation. The
operator uses the original image, coil maps and Fourier trajectory. The
NFFT introduces a separate interpolation error.

Following [Symbols and notation](/theory/symbols), we write $R_0$ and
$S^{(0)},\widehat q^{(0)}$ for the rank and factors before recompression
and $R$ and $S,\widehat q$ for their final values. Without recompression,
these values are unchanged. All readouts encode the same unknown image.

There are $N_t$ samples per readout and $N_{\mathrm{ro}}$ readouts
(`nSam` and `nDyn` in Julia). [Direct Shared](/guide/direct-shared)
constructs shared factors without a local rSVD. All shared methods
approximate the same residual matrix $H\approx QS^H$ and use the same
forward, adjoint and weighted normal formulas. Here $Q=\widehat q$ denotes
the stacked temporal factor before [phase folding](#final-residual-representation).

## Method overview

<IncrementalSharedFigure />

**Figure 1. Incremental Shared reconstruction.**
(a) Local rSVD factors are combined into a shared spatial basis and
readout-specific temporal factors. (b) Readouts $i$ are
processed sequentially; residual spatial modes extend the basis, and earlier
coefficient blocks are zero-padded. Here
$\widetilde V_i=V_{i,L}\Sigma_{i,L}$, the local rank $L$ is fixed, and the shared
rank $R$ adapts and may exceed $L$.

The figure shows the default shared rSVD construction with
`global_basis_tol=nothing` and `global_basis_rank=nothing`, so $R=R_0$. The tolerance $\tau$ controls relative
spatial-factor error, not image error. Without sample batching, the indicated
NUFFT counts apply per coil to one forward or adjoint application; they are
not runtime speedup factors.

This schematic omits [optional final recompression](#optional-final-global-recompression).
The stored temporal factors also include normalization and the NFFT centre
correction, as detailed in [phase folding](#final-residual-representation).
The full residual model, including the [2D residual terms](#residual-encoding-matrix)
and [optional concomitant phase](#concomitant-phase-in-the-residual-model),
is described below.

The default path is easiest to follow in this order:

1. [Local rSVD](#per-dynamic-randomized-svd) constructs $U_{i,L},\widetilde V_i$.
2. [Incremental sharing](#incremental-shared-spatial-basis) builds a spatial
   basis and saved coefficient blocks; earlier blocks are zero-padded when
   the basis grows.
3. [Temporal assembly](#final-residual-representation) forms
   $\widehat q_i^{(0)}=U_{i,L}\bar C_i^H$.
4. [Optional recompression](#optional-final-global-recompression) rotates
   and may truncate the completed representation.
5. [Phase folding and NFFT](#forward-and-adjoint-operators) implement the
   final forward, adjoint, and weighted normal operators.

The local and incremental stages introduce separate approximation errors.
Temporal assembly and phase folding add no intended truncation. Optional
final recompression adds error relative to the already shared representation.
It cannot recover components discarded earlier.

## Relation to previous methods

Separable temporal-spatial representations of higher-order MRI encoding have previously been obtained using singular-vector separation, and related decompositions are used in expanded-model reconstruction such as MaxGIRF. [[2]](/references#ref-2) [[3]](/references#ref-3) The randomized range-finding step used here follows standard rSVD methods. [[4]](/references#ref-4)

HighOrderMRI combines matrix-free per-dynamic factorization with an incrementally constructed shared spatial basis and a global-trajectory NFFT representation. The resulting shared basis is not an exact post-hoc global SVD of all dynamic-specific matrices. Consequently, the Eckart-Young optimality result for a truncated SVD of a fixed matrix does not apply directly to the completed incremental representation. [[5]](/references#ref-5)

Related inverse problems include hybrid regularization with static
off-resonance correction [[18]](/references#ref-18) and Cartesian MaxGIRF
for EPI with gradient nonlinearity and concomitant fields.
[[19]](/references#ref-19) Their field models and reconstruction objectives
should be specified separately from the choice of low-rank factorization.

The implementation's contribution is the combination of singular-value-weighted
online sharing, matrix-free phase products and reuse of the completed common
basis over the full Fourier trajectory. SVD, randomized range finding and
subspace projection are established tools. Related group-patch joint compression
also exploits MRI encoding redundancy, including B0 and RF modulations, with a
different construction and grouping objective. [[20]](/references#ref-20)
Claims about reduced memory, construction cost or reconstruction time require
measurements at matched accuracy; these properties do not follow from an
optimal-rank theorem for the incremental algorithm.

A direct global SVD/rSVD remains a useful approximation-quality reference when memory permits because all dynamics can be considered jointly. The incremental method instead targets memory-bounded construction and scalable execution. These alternatives are distinguished explicitly in [Scientific validation strategy](/guide/validation).

Shared subspace and hierarchical POD constructions also have established mathematical foundations, including HAPOD. [[23]](/references#ref-23)
HAPOD's tree construction and tolerance allocation differ from this streaming
merge; its error theorem is not a certificate for the present implementation.

For local fixed-precision approximation, Yu et al. give QB energy identities with orthogonality and finite-precision requirements. [[21]](/references#ref-21) Demmel et al. describe TSQR, a stable alternative to forming a tall matrix's Gram before SVD. [[22]](/references#ref-22) These are numerical references, not additional constructor backends.

## Residual encoding matrix

For readout $i$, the residual phase $\psi_{jiv}$ (cycles) determines
the complex modulation $H_i\in\mathbb C^{N_t\times N_v}$.

$$
\begin{aligned}
\psi_{jiv} &= t_{ji}\Delta f_{0,v}
+ \sum_{\ell\in\mathcal R} k_{\ell,ji}b_{\ell,v}
+ \phi_{\mathrm{con},i}(j,v), \\
H_i(j,v) &= \exp(\mathrm{i}2\pi\psi_{jiv}).
\end{aligned}
$$

All phase features are real. Time is in seconds, the off-resonance map is in
Hz, and each integrated coefficient/basis product is in cycles; the forward
phase sign is positive. Stacking every actual readout gives

$$
H=\begin{bmatrix}H_1\\ \vdots\\ H_{N_{\mathrm{ro}}}\end{bmatrix}
\in\mathbb C^{N\times N_v},\qquad
N=N_tN_{\mathrm{ro}},\qquad \|H\|_F^2=NN_v.
$$

This matrix excludes coil sensitivities, data weights, zeroth-order phase,
NFFT terms, centre correction and normalization. Its relative Frobenius error
provides a common comparison across methods. Incremental sharing controls
the error in retained local spatial factors at each update.

In 3D, $\mathcal R$ begins with the second-order terms. In 2D, the $z$ first-order term remains in $\mathcal R$ because only the $x$ and $y$ first-order terms are represented by the 2D NFFT. The setup products do not require a full $H_i$. The chunked backend does
materialize phase and encoding tiles; a chunk covering every masked voxel
can materialize the complete matrix for that dynamic. Fused kernels accumulate
the products directly. Matrix-free products still require sketch, factor,
and workspace storage.

## Concomitant phase in the residual model

The optional term in the residual exponent is zero when `concomitant=nothing`. For supplied coefficients,

$$
\begin{aligned}
\phi_{\mathrm{con},i}(j,v) &= c_1(j,i)z_v^2+c_2(j,i)(x_v^2+y_v^2)\\
&\quad + c_3(j,i)x_vz_v+c_4(j,i)y_vz_v.
\end{aligned}
$$

The four basis columns and corresponding coefficient rows are appended before residual basis construction. This applies to the selected shared or per-readout representation; the nominal first-order NFFT trajectory is unchanged. `recon_terms` selects only the original spherical-harmonic rows, and `kspha` still has 9 or 16 rows at the public interface.

```julia
op = HighOrderLowRankOp(grid, kspha_dynamic, times_dynamic;
    fieldmap, csm, mask,
    concomitant=concomitant_coefficients,  # (4,nSam,nDyn), cycles/m²
)
```

A single-dynamic call also accepts `(4,nSam)`. With `concomitant=nothing`, no extra phase buffers are appended. Match the coefficient coordinate frame and physical origin to the grid, and convert rad/m² to cycles/m² by dividing by $2\pi$. Do not multiply these integrated coefficients by `times` again. See the [encoding model](/theory/encoding-model#optional-concomitant-phase) for the common convention.

## Per-dynamic randomized SVD

Let $L$ denote `L_rank`, $p$ denote `rsvd_oversample`, and $L_{\mathrm{sk}}=L+p$. For each dynamic, a random test matrix

$$
\Omega_i\in\mathbb C^{N_v\times L_{\mathrm{sk}}}
$$

is generated, and the randomized range sketch is computed as

$$
Y_i
=
H_i\Omega_i,
\qquad
Q_i
=
\operatorname{thinQ}(Y_i)
\in\mathbb C^{N_t\times L_{\mathrm{sk}}}.
$$

Here $Q_i$ is the thin QR factor. Its columns span a space containing
the sketch range, with an orthonormal completion if the sketch is rank
deficient. The projected adjoint matrix is then

$$
B_i
=
H_i^H Q_i
\in
\mathbb C^{N_v\times L_{\mathrm{sk}}}.
$$

Products with $H_i$ and $H_i^H$ are evaluated matrix-free from `times`, `fieldmap`, the residual rows of `kspha`, and the corresponding spatial basis functions. For a fixed configuration, dynamic $i$ uses the deterministic seed

$$
s_i
=
s_0+i-1.
$$

The current implementation uses one Gaussian sketch and QR range finding,
without power iteration. The retained rank $L$ is configured rather than
chosen by an original-phase error tolerance. The sketch width must satisfy
$L+p\leq\min(N_t,N_v)$.

With voxel-distributed setup, worker $g$ uses the seed
$s_{i,g}=s_i+1{,}000{,}003(g-1)$ for its sketch rows. Reproducibility therefore
requires the same backend and voxel partition, not just the same base seed.

### Direct SVD finalization

For `rsvd_finalize=:svd`, let

$$
B_i
=
P_i\Sigma_i (Z_i^{\mathrm{svd}})^H.
$$

Retaining the first $L$ singular triplets gives

$$
U_{i,L}
=
Q_i Z_{i,L}^{\mathrm{svd}},
\qquad
\widetilde V_i
=
P_{i,L}\Sigma_{i,L},
$$

and therefore

$$
H_i
\approx
U_{i,L}\widetilde V_i^H.
$$

Because $Q_i$ and $Z_{i,L}^{\mathrm{svd}}$ have orthonormal columns,

$$
U_{i,L}^H U_{i,L}
=
I_L.
$$

The singular values of the projected matrix $B_i$ are absorbed into the
spatial factor $\widetilde V_i=V_{i,L}\Sigma_{i,L}$, where $V_{i,L}=P_{i,L}$.
They need not equal the leading singular values of the full $H_i$.
The retained local energy is therefore

$$
\eta_i
=
\lVert\widetilde V_i\rVert_F^2
=
\sum_{l=1}^{L}\sigma_{i,l}^2.
$$

### Small-Gram finalization

For `rsvd_finalize=:gram`, the implementation forms

$$
G_i
=
B_i^H B_i
\in
\mathbb C^{L_{\mathrm{sk}}\times L_{\mathrm{sk}}}
$$

and diagonalizes

$$
G_i
=
Z_i^{\mathrm{svd}}\Lambda_i (Z_i^{\mathrm{svd}})^H,
\qquad
\Lambda_i
=
\Sigma_i^2.
$$

The retained factors are recovered as

$$
U_{i,L}
=
Q_i Z_{i,L}^{\mathrm{svd}},
\qquad
\widetilde V_i
=
B_i Z_{i,L}^{\mathrm{svd}}.
$$

If $B_i=P_i\Sigma_i (Z_i^{\mathrm{svd}})^H$, then
$B_iZ_{i,L}^{\mathrm{svd}}=P_{i,L}\Sigma_{i,L}$. In exact arithmetic, the
Gram and direct-SVD routes therefore give the same projected singular values
and optimal projected error. Their retained approximation agrees when they
choose the same leading invariant subspace; a tie at the truncation boundary
can give different, equally optimal subspaces. The Gram formulation avoids a
direct SVD of the tall $N_v\times L_{\mathrm{sk}}$ matrix but squares its
condition number. The single-device implementation checks for non-finite
values, significant negative eigenvalues, and degeneracy and can fall back to
the direct SVD if the Gram result fails these checks.
Voxel-distributed setup requires Gram finalization and reports failure when
its eigensystem is invalid; it does not silently switch to a distributed SVD.

### Local projection error and sketch conditioning

In exact arithmetic, either supported finalization gives
$\widetilde V_i=H_i^HU_{i,L}$ and $U_{i,L}^HU_{i,L}=I$.
Consequently the retained local approximation is an orthogonal projection:

$$
H_{i,\mathrm{loc}}=U_{i,L}U_{i,L}^HH_i,\qquad
U_{i,L}^H(H_i-H_{i,\mathrm{loc}})=0.
$$

Within the column space of $Q_i$, the small SVD supplies the best rank-$L$
approximation. It need not equal the best rank-$L$ approximation to $H_i$.
More explicitly, with $P_{Q_i}=Q_iQ_i^H$,

$$
\|H_i-H_{i,\mathrm{loc}}\|_F^2
=\|(I-P_{Q_i})H_i\|_F^2
+\sum_{h>L}\sigma_h(Q_i^HH_i)^2.
$$

This separates missed range information from truncation within that range.
For a full SVD partition $H_i=\mathcal U\Sigma\mathcal V^H$ at rank $L$,
write $\Omega_1=\mathcal V_1^H\Omega_i$ and
$\Omega_2=\mathcal V_2^H\Omega_i$. If $\Omega_1$ has full row rank,
the range-and-truncate construction satisfies the deterministic bound

$$
\|H_i-H_{i,\mathrm{loc}}\|_F^2
\leq \|\Sigma_2\|_F^2
+\|\Sigma_2\Omega_2\Omega_1^\dagger\|_F^2.
$$

To see this, the rank-$L$ candidate $H_i\Omega_i\Omega_1^\dagger
\mathcal V_1^H$ has columns in the sketch range. In SVD coordinates its error
has squared norm equal to the right-hand side; the optimal small-SVD truncation
within that range cannot do worse. This argument uses conjugate transposes
and applies to complex matrices. Randomized estimates for the sketch term
require their distribution and oversampling assumptions; a seed or fixed $L$
is not an observed-error certificate. [[4]](/references#ref-4)

The local identity $\|H_i-H_{i,\mathrm{loc}}\|_F^2
=\|H_i\|_F^2-\|\widetilde V_i\|_F^2$ also assumes the stated
orthogonality and exact products. Subtracting nearly equal energies is a
poor numerical residual estimator for tight tolerances. Fixed-precision QB
methods discuss these requirements explicitly. [[21]](/references#ref-21)

## Independent per-readout representation

Set `method=:per_readout` to retain each local pair
$U_{i,L},\widetilde V_i$ directly, bypassing the shared-basis construction:

```julia
op = HighOrderLowRankOp(grid, kspha, times;
    fieldmap, csm, mask,
    method=:per_readout,
    L_rank=6,
    rsvd_oversample=5,
)
```

For each readout and coil, let $\bar u_{i,l}$ include the temporal
phase and normalization factors. Write $\mathbf c_c$ for the full-grid
coil sensitivity vector, and extend the masked spatial factor
$\widetilde v_{i,l}$ by zeros to the full image grid, denoted
$\widetilde v_{i,l}^{\uparrow}$. The forward operation is

$$
A_{i,c}m \approx \sum_{l=1}^{L}
\operatorname{diag}(\bar u_{i,l})\mathcal F_i
\left(m\odot\mathbf c_c\odot\overline{\widetilde v_{i,l}^{\uparrow}}\right).
$$

The same zeroth-order phase, centre correction, and normalization are folded
into the temporal factors. With resident factors, one NFFT plan is cached per readout, giving
$N_{\mathrm{ro}} L N_c$ transforms per forward or adjoint evaluation. Streaming and
regeneration instead update a plan for the current readout within each cache. The spatial
factor bank has $N_v N_{\mathrm{ro}} L$ complex entries; cached plans also consume
memory. This baseline can therefore require substantially more memory than
the shared layout.

### CPU storage and GPU lookahead

To bound GPU memory for a large independent factor bank, keep the factors in
host RAM and use a readout queue:

```julia
op = HighOrderLowRankOp(grid, kspha, times;
    fieldmap, csm, mask,
    arrayType=CuArray,
    method=:per_readout,
    per_readout_storage=:cpu,
    per_readout_cache_size=5,
    L_rank=6,
    rsvd_oversample=5,
)
```

Each normal-operator worker caches at most five readouts in this example. A
separate CUDA stream copies future factors through one pinned host staging
buffer. A single NFFT plan per worker updates its trajectory on the compute
stream. Ready/consumed events prevent a slot from being used
before its transfer completes or overwritten before its transforms finish.
Completed slots are replenished while another slot computes. The same queue
is used by the forward, adjoint, and multi-GPU normal operator. The
source operator owns a separate queue for forward and standalone adjoint
evaluations on the primary GPU.

Once the multi-GPU normal backend
has been initialized, full-grid CUDA adjoints reuse its workers and queues, distributing
readouts and evaluating all coils for each readout together. Each spatial
factor block is then transferred once across the worker group. This also
parallelizes the solver's initial adjoint without changing its weights or
independent spatial factors.

For CG itself, select `normal_distribution=:readout` to assign disjoint
readout ranges to workers, evaluating all coils for each assigned readout.
Each factor block is then streamed once across the worker group per normal
application, while all coil sensitivity maps are kept on each active GPU.
`normal_distribution=:channel` retains the existing coil partition, with each
worker traversing every readout. These compute the same weighted normal
operator up to floating-point summation order.

Only storage and scheduling change: the full independent spatial bank still
occupies $N_v N_{\mathrm{ro}} L$ complex entries in host RAM. The default `per_readout_storage=:gpu` materializes independent factors and
plans on the selected array backend: GPU for `CuArray`, CPU for `Array`.
The `:cpu` and `:regenerate` modes require CUDA and bound cache slots rather
than the complete host/device memory footprint.

### Pipelined setup aggregation

Voxel-distributed per-readout setup uses `per_readout_gather=:pipeline` by
default when gathering spatial blocks. Each GPU has two pinned host buffers and a separate collector worker.
Downloads and host writes can overlap later rSVD phases. A CUDA event delays
the next overwrite of the spatial factor until its download finishes; a host
buffer is reused only after its final write completes. The queue is bounded
to two outstanding readouts. `per_readout_gather=:synchronous` retains the
blocking gather for comparisons. The independent factors and their precision
are unchanged. Resident and streamed modes gather the full host bank.
Regeneration gathers only the selected host-cache blocks, if any.

Provide threads for compute workers, factor collectors, and a coordinator
when using the pipeline. A smaller thread count can reduce overlap while
the queue remains bounded. See [runtime requirements](/guide/multi-gpu#runtime-requirements).

### On-demand regeneration

When the independent spatial bank exceeds host RAM, use
`per_readout_storage=:regenerate` with `rsvd_distribution=:voxel`,
`rsvd_backend=:kernel` and `rsvd_finalize=:gram`. This retains each readout's
original unmodulated $Q_i$ and the first $L$ columns $Z_{i,L}^{\mathrm{svd}}$
of the Gram rotation and generates

$$
\widetilde V_i = (H_i^H Q_i) Z_{i,L}^{\mathrm{svd}}
$$

with the existing matrix-free adjoint kernel. Uncached spatial blocks are generated as needed, rather than materializing
the complete spatial bank. No additional singular-value truncation is
introduced; GPU partition/GEMM geometry may change rounding, so validate the
factor and operator errors for the workload. The temporal normalization and
zeroth-order/centre phases remain in the operator's `q`, separately from Q/Z.

`per_readout_cache_size=1` generates and consumes factors serially. Values of
`2` or more enable an independent producer task/stream to prepare future
readouts while the consumer evaluates all coils of the current readout.
Each slot has ready/consumed events and is never overwritten while in use.
Generation and NUFFT share GPU compute resources; lookahead is an opportunity
to overlap work, not a guarantee that generation cost disappears.

`per_readout_host_cache_bytes` sets an optional host factor budget (default
zero). Whole factor blocks from a fixed, evenly spaced subset are materialized
during setup; all GPU workers reuse the same bank. Fixed residency avoids
evicting every cached readout during repeated sequential CG sweeps. The budget
excludes Q/Z, field maps, generator workspaces, pinned staging and GPU slots.
The source operator and each normal worker own bounded GPU slots and a
generator workspace; `close(op)` releases these workers/caches, which are
recreated lazily if the operator is subsequently reused.

### Comparison scope

Both representations use the same local rSVD model. Changing
`method` selects independent or shared factors.
`shared_rank_max` and `shared_basis_tol` are unused for independent factors;
`global_basis_tol` and `global_basis_rank` must both be `nothing` for `method=:per_readout`. A zero shared tolerance still constructs a shared basis and does
not select the independent representation. See the
[storage reference](/reference/highorderlowrankop#per-readout-parameters).

The independent factorization and per-readout NUFFT sums follow the
[MAXGIRF author's encoding implementation](https://github.com/usc-mrel/lowfield_maxgirf/blob/637719ce1d96e26323803c0abe7607e8d598d3c0/src/encoding_lowrank_maxgirf.m).
This switch retains HighOrderMRI's local rSVD implementation. Supply
`concomitant` separately to include its phase; the layout does not estimate
physical coefficients or promise bitwise reproduction of the MATLAB
reconstruction.

## Updating the Incremental Shared basis {#incremental-shared-spatial-basis}

Independent local factorizations would retain up to $N_{\mathrm{ro}}L$ spatial columns. HighOrderMRI instead constructs one orthonormal spatial basis sequentially across dynamics.

Before processing dynamic $i$, let

$$
S_{i-1}
\in
\mathbb C^{N_v\times R_{i-1}},
\qquad
S_{i-1}^H S_{i-1}
=
I.
$$

The current spatial factor is first projected onto the existing basis,

$$
C_i^{\mathrm{old}}
=
S_{i-1}^H\widetilde V_i,
$$

and the residual is

$$
Z_i
=
\widetilde V_i
-
S_{i-1}C_i^{\mathrm{old}}.
$$

A second projection/subtraction is performed in the implementation and the corresponding correction is accumulated in $C_i^{\mathrm{old}}$ to reduce finite-precision loss of orthogonality.

The residual Gram matrix is decomposed with eigenvalues in descending order as

$$
Z_i^H Z_i
=
T_i\Lambda_i^{(R)}T_i^H.
$$

The residual Gram is accumulated in ComplexF64 on both local and
voxel-distributed paths, including for Float32 input factors. Its small
eigendecomposition and spectral rank selection use Float64; stored basis
vectors, coefficients, and NFFT products retain the requested precision.
This behavior is automatic. It applies to the incremental shared residual
Gram, separately from local rSVD finalization.

The minimum number $r_i$ of additional basis vectors is selected such that

$$
\sqrt{
\frac{
\sum_{h=r_i+1}^{L}\lambda_{i,h}^{(R)}
}{
\eta_i
}}
\leq
\tau,
$$

where $\tau$ is `shared_basis_tol`. The denominator $\eta_i$ is the retained
energy of the local rank-$L$ factor, not the untruncated $H_i$ energy.
Nonnegative residual eigenvalues below a numerical floor are set to zero
before this selection. Near-zero retained energy also returns without adding
directions. Reported shared errors are therefore numerical residual estimates,
not rigorous certificates of arbitrarily small original-phase error.

For the selected positive residual eigenvalues, the appended basis vectors are

$$
S_{i,\mathrm{new}}
=
Z_iT_{i,1:r_i}
\left[\Lambda_{i,1:r_i}^{(R)}\right]^{-1/2}.
$$

Write the appended residual modes as $Q_i^{\mathrm{add}}=S_{i,\mathrm{new}}$; these differ from the local randomized range basis $Q_i$. The basis is updated according to

$$
S_i
=
\begin{bmatrix}
S_{i-1}&S_{i,\mathrm{new}}
\end{bmatrix},
$$

and the coefficient block for the current dynamic is completed as

$$
C_i^{\mathrm{new}}
=
S_{i,\mathrm{new}}^H\widetilde V_i,
\qquad
C_i^{\mathrm{ins}}
=
\begin{bmatrix}
C_i^{\mathrm{old}}\\
C_i^{\mathrm{new}}
\end{bmatrix}.
$$

At insertion, $R_i=R_{i-1}+r_i$ counts the columns of $S_i$ and
$C_i^{\mathrm{ins}}\in\mathbb C^{R_i\times L}$ gives

$$
\widetilde V_i
\approx
S_i C_i^{\mathrm{ins}}.
$$

If the required accumulated rank would exceed `shared_rank_max`, setup terminates with an error rather than relaxing the requested rank bound.

### Streaming coefficient representation

The implementation is memory bounded: after dynamic $i$ has been processed, $\widetilde V_i$ is not retained. When later dynamics append basis columns, earlier coefficient blocks are extended with zeros rather than recomputed.

Let

$$
S^{(0)}
\equiv
S_{N_{\mathrm{ro}}}
\in
\mathbb C^{N_v\times R_0}
$$

be the completed shared basis, and let $\bar C_i\in\mathbb C^{R_0\times L}$ denote the stored coefficient block obtained by zero-padding $C_i^{\mathrm{ins}}$ to the accumulated rank $R_0$. The implementation satisfies the approximation

$$
\widetilde V_i
\approx
S^{(0)}\bar C_i.
$$

For an earlier dynamic, however, the stored coefficient block is generally not the orthogonal projection onto the completed basis:

$$
\bar C_i
\neq
(S^{(0)})^H\widetilde V_i.
$$

Appending basis columns and padding earlier coefficient blocks with zeros leaves the previously stored approximation unchanged. The final coefficients should therefore be interpreted as streaming coefficients associated with the incremental construction, rather than as coefficients from a post-hoc global projection.

### Optional no-add check

`shared_noadd_check=false` is the default. With voxel-distributed shared
rSVD, the opt-in check can avoid the residual-Gram eigendecomposition when
the existing basis is already sufficient. It keeps the original two-pass
projection, coefficient correction, and full residual computation.

For a nonempty shared basis, workers sum the residual energy in FP64:

$$
e_i=\sum_g\lVert Z_{i,g}\rVert_F^2.
$$

A conservative guard compares this energy with $\tau^2\eta_i$. Only a safely
sub-threshold result skips residual-Gram construction and its eigensolve.
The first update, near-threshold or non-finite energies, and insufficient
guard margins use the original Gram path. The diagnostic on an early return
uses the full residual norm and can differ from the original diagnostic after
tiny eigenvalues are discarded; that difference is not used to construct factors.

This is a setup optimization for the default rSVD method. It neither prunes
ranks during CG nor selects the reconstruction distribution. Conditions and
defaults are listed in the [LowRank reference](/reference/highorderlowrankop#optional-no-add-check).

## Optional final global recompression

The completed incremental representation is
$\widehat q^{(0)}(S^{(0)})^H$, with $R_0$ columns in each factor.
Omitting both `global_basis_tol` and `global_basis_rank` retains
$\widehat q=\widehat q^{(0)}$, $S=S^{(0)}$ and $R=R_0$. The
[fixed-rank or weighted case](#fixed-rank-and-weighted-recompression)
uses both factor Grams. With only `global_basis_tol` set to a nonnegative
$\epsilon_g$, the implementation forms

$$
(\widehat q^{(0)})^H\widehat q^{(0)}
=Z_{\mathrm g}\operatorname{diag}(\mu_1,\ldots,\mu_{R_0})Z_{\mathrm g}^H,
\qquad \mu_1\geq\cdots\geq\mu_{R_0}\geq0.
$$

If $(S^{(0)})^HS^{(0)}=I$, these are the squared singular values of the
completed representation. For non-negligible total energy, retain the
smallest positive rank $R$ satisfying

$$
\frac{\sum_{h=R+1}^{R_0}\mu_h}{\sum_{h=1}^{R_0}\mu_h}
\leq\epsilon_g^2,
\qquad
\widehat q=\widehat q^{(0)}Z_{\mathrm g,R},
\qquad S=S^{(0)}Z_{\mathrm g,R}.
$$

For a nonempty input representation, the implementation keeps at least one
direction. The displayed rotation is used when the rank is reduced; when
all columns are retained, the input factors are returned unchanged without
rotation. Numerically negligible total energy also leaves the factors unchanged. The reported
relative error is additional to local rSVD and incremental sharing error.
It does not recover earlier discarded components or certify image error.
Gram and basis-orthogonality roundoff remain separate numerical limitations.
Recompression occurs before the temporal phase and normalization folding.
For `global_basis_tol >= 1`, the current reported discarded-energy diagnostic
can be inconsistent with the forced minimum rank of one. Do not treat that
diagnostic as a checked error bound in this range; no numerical implementation
change is included here.

### Sampled construction and coefficient refitting

`shared_fit_samples` replaces the saved local temporal coefficients with an
all-time gappy fit to the completed spatial basis. If $J$ fitting voxels are
selected by $M_J$, the unscaled coefficients are

$$
\widehat q^{(0)}=HM_J^T\bigl((M_JS^{(0)})^\dagger\bigr)^H.
$$

The code forms the sampled pseudoinverse in ComplexF64 and evaluates all
original time rows in chunks. Without `shared_readout_count`, every readout
still contributes local factors to the basis. With that option, readouts
are selected by farthest-point traversal of a sampled phase-geometry proxy:
1024 spatial draws with replacement estimate feature covariance. Seven
evenly spaced sample positions are rounded to ADC indices and duplicates
removed. Selected readouts are processed in acquisition order. The original readout indices
determine their local rSVD seeds. Fitting voxels are sampled uniformly without
replacement. The default Direct Shared Global policy uses pivoted QR.

After refitting, the columns of $\widehat q_i^{(0)}$ need no longer lie in
the range of the local $U_{i,L}$. The local-projection error identities
[below](#two-stage-approximation-error) therefore describe the original
construction, not this opt-in path. The [gappy-fit bound](/theory/joint-adaptive-low-rank#oversampled-coefficient-fitting)
applies under its full-rank and orthogonality assumptions. Reported phase
checks sample the original H; they are diagnostics and do not enforce a
full-H acceptance tolerance.

### Fixed-rank and weighted recompression

`global_basis_rank` selects a fixed rank. Supplying `global_basis_weights`
or `global_basis_coil_weighting=true` requires either `global_basis_rank`
or `global_basis_tol`. These fixed-rank or weighted cases use a path that
accounts for the actual spatial Gram. For input factors $\widehat q^{(0)},S^{(0)}$,
let $D_t,D_v$ be nonnegative diagonal metric weights, with identity defaults:

$$
G_q=(\widehat q^{(0)})^HD_t\widehat q^{(0)},\qquad
G_s=(S^{(0)})^HD_vS^{(0)},\qquad T=G_s^{1/2}.
$$

When $G_s$ is positive definite, take the leading eigenvectors $Z_R$ of
$TG_qT$ and set

$$
\widehat q=\widehat q^{(0)}TZ_R,\qquad S=S^{(0)}T^{-1}Z_R.
$$

In exact arithmetic, $D_v^{1/2}S^{(0)}T^{-1}$ has orthonormal columns.
Consequently this truncation minimizes
$\|D_t^{1/2}(\widehat q^{(0)}(S^{(0)})^H-\widehat qS^H)D_v^{1/2}\|_F$
over products of rank at most $R$. For descending eigenvalues $\nu_h$ of
$TG_qT$, the squared weighted error is $\sum_{h>R}\nu_h$. A fixed rank
sets $R$ directly. With a tolerance, the builder chooses the smallest
positive $R$ satisfying $\sum_{h>R}\nu_h\leq\epsilon_g^2\sum_h\nu_h$.
If the total weighted energy vanishes, this rule keeps one column and
reports zero error. The implementation accumulates both Grams in ComplexF64,
requires $\lambda_{\min}(G_s)>10^{-12}\lambda_{\max}(G_s)$ and rounds
the two rotation maps to the factor precision before multiplication.

`global_basis_weights` supplies $D_t$ as already squared sample weights;
the coil option supplies $D_v(v,v)=\sum_c|C_{vc}|^2$. Each supplied diagonal
must be finite with positive total weight. It is normalized to mean one, which leaves relative weighted errors unchanged.
These weights define compression only; the solver retains its own weights.
None of these options is enabled by default.

## Construction scope {#direct-joint-shared-basis}

<a id="phase-geometry-and-representative-snapshots"></a>
<a id="weighted-snapshot-pod"></a>
<a id="oversampled-coefficient-fitting"></a>
<a id="rank-selection-and-final-audit"></a>

[Direct Shared](/theory/joint-adaptive-low-rank) selects one snapshot prefix
that passes every readout check or rotates the parent coefficients under the default Global
policy. [Dual Region](/guide/direct-shared-global#dual-region-policy) and
[Weighted CUR](/theory/weighted-cur) also check an ROI separately.
The following operator formulas apply to all completed shared factors.

## Final residual representation

The default incremental path assembles the unscaled temporal factor

$$
\widehat q_i^{(0)}=U_{i,L}\bar C_i^H
\in\mathbb C^{N_t\times R_0},
\qquad
H_i\approx\widehat q_i^{(0)}(S^{(0)})^H.
$$

After any refitting and recompression, stack readouts with the ADC index
varying fastest. Write $u=j+(i-1)N_t$. Every shared construction supplies

$$
H\approx QS^H,\qquad
Q=\widehat q\in\mathbb C^{N\times R},\qquad S\in\mathbb C^{N_v\times R}.
$$

Here $Q$ contains the final pure temporal rows. The subscripted $Q_i$ in
the rSVD derivation denotes a local orthonormal range basis. The final
$Q$ and $S$ need not have orthonormal columns. In particular, coil-weighted
recompression uses a weighted spatial metric.

Setup multiplies each temporal row once by the zeroth-order modulation
$d_{0,ji}=\exp(\mathrm{i}2\pi k_{0,ji})$, the parity-dependent NFFT centre
correction $c_{\mathrm{ctr},ji}$ and the mask normalization. The stored
`op.q` is $q$ with rows

$$
q(u,:)=q_i(j,:)=\frac{d_{0,ji}\,c_{\mathrm{ctr},ji}}{\sqrt{N_v}}Q(u,:).
$$

For a check against pure $H$, multiply the corresponding row of
`op.q` by $\sqrt{N_v}\,\overline{d_{0,ji}c_{\mathrm{ctr},ji}}$ before
combining it with the conjugated row of `op.basis`. Use the active
[phase conventions](/theory/encoding-model), including any disabled
zeroth-order or centre correction. The first-order Fourier phase on
the active axes stays in the NFFT.

## Forward and adjoint operators

Let $\mathcal F$ denote the global NFFT containing the first-order trajectories
of all dynamics, $s_r$ column $r$ of the shared basis on the mask, and $q_r$
column $r$ of the stored sample-domain coefficient matrix. In the operator
formulas below, $s_r^{\uparrow}$ extends $s_r$ by zeros to the full image grid;
$m$ and the coil vector $\mathbf c_c$ also use that full grid. For receive coil $c$,

$$
A_c m
\approx
\sum_{r=1}^{R}
\operatorname{diag}(q_r)
\mathcal F
\left(m\odot\mathbf c_c\odot\overline{s_r^{\uparrow}}\right).
$$

The complex conjugation of $s_r$ follows from $H_i\approx\widehat q_iS^H$.

The corresponding multi-coil adjoint is

$$
A^Hy
\approx
\sum_{r=1}^{R}
s_r^{\uparrow}\odot
\sum_{c=1}^{N_c}
\overline{\mathbf c_c}\odot
\mathcal F^H
\left(\overline{q_r}\odot y_c\right).
$$

These expressions agree with the implemented conjugation pattern: the forward operator multiplies the image by the coil sensitivity and the conjugated shared-basis vector before the NFFT, whereas the adjoint applies the conjugated temporal coefficient, the NFFT adjoint, the conjugated coil sensitivity, and the non-conjugated shared-basis vector.

Without sample batching, each shared transform evaluates the concatenated
trajectory. The number of NFFT evaluations per forward or adjoint application is

$$
N_{\mathrm{NFFT}}
=
R N_c.
$$

For independent per-dynamic spatial factorizations, the corresponding transform count would scale approximately as $N_{\mathrm{ro}}LN_c$. This comparison concerns the number of NFFT evaluations and does not imply runtime independence from the number of samples or dynamics.

### Weighted normal and rank execution

Let $W_c\in\mathbb C^{N\times N}$ be the raw sample-weight block for coil
$c$, and $W=\operatorname{diag}(W_1,\ldots,W_{N_c})$ the full data weighting
operator. `recon_HOOp` repeats the same block for every coil. The data normal
is $\sum_c A_c^H W_c^H W_c A_c$. For a rank partition
$A_c=\sum_g A_{c,g}$, its application must preserve

$$
A^H W^H W A m
=\sum_c\sum_g A_{c,g}^H W_c^H W_c
\left(\sum_h A_{c,h}m\right).
$$

Summing only per-rank normals omits the $g\ne h$ terms. The rank backend
sums partial forward signals on the host and broadcasts each complete signal.
Workers then apply the same squared weights and their local adjoints;
partial images are summed. Channel distribution instead partitions independent
receive coils and sums their complete normal images. These decompositions
preserve the chosen low-rank representation rather than adding a new truncation.

For rank batch size $B$, a forward or adjoint traverses
$\lceil N/B\rceil$ batches. Its aggregate transform count is then
$RN_c\lceil N/B\rceil$, with fewer samples in each transform. A normal application executes both
forward and adjoint passes. Sample batching does not remove sample rows or factor columns and does not bound
complete factor, image-grid, host-master, or solver storage. See
[rank execution and batching](/guide/multi-gpu#rank-distributed-shared-execution)
for constraints, the short-tail backend limitation, and resource management.

## Two-stage approximation error

For the default incremental path without sampled refitting, the approximation
before optional recompression and phase folding is

$$
H_i
\longrightarrow
U_{i,L}\widetilde V_i^H
\longrightarrow
U_{i,L}\bar C_i^H (S^{(0)})^H
=
\widehat q_i^{(0)}(S^{(0)})^H.
$$

The triangle inequality gives

$$
\begin{aligned}
\lVert H_i-\widehat q_i^{(0)}(S^{(0)})^H\rVert_F
&\leq
\lVert H_i-U_{i,L}\widetilde V_i^H\rVert_F\\
&\quad+
\lVert U_{i,L}(\widetilde V_i-S^{(0)}\bar C_i)^H\rVert_F.
\end{aligned}
$$

Since $U_{i,L}^HU_{i,L}=I_L$,

$$
\lVert U_{i,L}(\widetilde V_i-S^{(0)}\bar C_i)^H\rVert_F
=
\lVert\widetilde V_i-S^{(0)}\bar C_i\rVert_F,
$$

and therefore

$$
\lVert H_i-\widehat q_i^{(0)}(S^{(0)})^H\rVert_F
\leq
\lVert H_i-U_{i,L}\widetilde V_i^H\rVert_F
+
\lVert\widetilde V_i-S^{(0)}\bar C_i\rVert_F.
$$

The first term is the local rSVD approximation error and the second term is the incremental shared-basis approximation error. `shared_basis_tol` controls only the second stage through a numerical tail estimate relative to the retained local energy $\eta_i$; it does not bound the local rSVD truncation error relative to the full matrix $H_i$.

### Orthogonal decomposition and a stacked bound

The orthogonal local projection permits a stronger identity than the triangle
inequality. The local residual is orthogonal to $U_{i,L}$, while both the local
and shared approximations have sample-domain columns in its range. Thus

$$
\|H_i-\widehat q_i^{(0)}(S^{(0)})^H\|_F^2
=\|H_i-H_{i,\mathrm{loc}}\|_F^2
+\|\widetilde V_i-S^{(0)}\bar C_i\|_F^2.
$$

Let $H$ stack all readouts, $H_{\mathrm{loc}}$ stack their local
approximations, and $H_{\mathrm{sh}}=\widehat q^{(0)}(S^{(0)})^H$.
If every accepted incremental update satisfies its actual residual condition
$\|\widetilde V_i-S^{(0)}\bar C_i\|_F^2\leq\tau^2\eta_i$, then

$$
\|H_{\mathrm{loc}}-H_{\mathrm{sh}}\|_F^2
\leq\tau^2\sum_i\eta_i=\tau^2\|H_{\mathrm{loc}}\|_F^2.
$$

Zero-padding old coefficient blocks preserves each old approximation, so this
inequality does not require a post-hoc refit to the final basis. With
$e_{\mathrm{loc}}=\|H-H_{\mathrm{loc}}\|_F/\|H\|_F$, orthogonality gives

$$
\frac{\|H-H_{\mathrm{sh}}\|_F^2}{\|H\|_F^2}
\leq e_{\mathrm{loc}}^2+\tau^2(1-e_{\mathrm{loc}}^2).
$$

This is a conditional exact-arithmetic result: the stacked bound needs the
true local projection and the stated actual residual inequalities.
Orthonormal spatial updates are additionally used to infer those residual
inequalities from the residual spectrum.
For numerical factors, orthogonality defects, phase-product roundoff and
weak-spectrum decisions add errors. The reported Gram-tail estimates are not
rigorous Float32 certificates. In particular $\tau=0.01$ alone cannot certify
1% total H error because $e_{\mathrm{loc}}$ remains unspecified.

### Additional final compression

For the stacked original phase matrix $H$, adding final recompression gives

$$
\begin{aligned}
\lVert H-\widehat qS^H\rVert_F
&\leq\lVert H-\widehat q^{(0)}(S^{(0)})^H\rVert_F\\
&\quad+\lVert\widehat q^{(0)}(S^{(0)})^H-\widehat qS^H\rVert_F.
\end{aligned}
$$

The unweighted final tolerance targets the second term relative to the
already shared representation. A weighted tolerance bounds the corresponding
weighted tail, which can ignore entries with zero weight. A fixed rank alone
sets no error threshold. Neither shared tolerance includes numerical NFFT
interpolation, floating-point operator evaluation, physical input errors, or
solver convergence. A phase-matrix Frobenius tolerance is not an image-error
guarantee.

Without sampled refitting, the local residual remains orthogonal to the
final representation. Each
recompressed readout still has sample-domain columns in the range of
$U_{i,L}$. Write $E_{\mathrm{sh}}=H_{\mathrm{loc}}-H_{\mathrm{sh}}$ and
$D_g=H_{\mathrm{sh}}-\widehat qS^H$. Then

$$
\|H-\widehat qS^H\|_F^2
=\|H-H_{\mathrm{loc}}\|_F^2+\|E_{\mathrm{sh}}+D_g\|_F^2.
$$

If the final stage actually satisfies
$\|D_g\|_F\leq\epsilon_g\|H_{\mathrm{sh}}\|_F$, the earlier shared
residual conditions give

$$
\frac{\|H-\widehat qS^H\|_F^2}{\|H\|_F^2}
\leq e_{\mathrm{loc}}^2+
\left(\tau\sqrt{1-e_{\mathrm{loc}}^2}
+\epsilon_g\frac{\|H_{\mathrm{sh}}\|_F}{\|H\|_F}\right)^2.
$$

The sharing error is orthogonal to the basis available at its insertion time,
but can have components along columns added later. A global rotation and
truncation can mix these columns, so $\langle E_{\mathrm{sh}},D_g\rangle_F$
need not vanish. Adding all three squared error percentages is therefore
unjustified. The optional legacy global stage
uses a coefficient Gram and subtractive tail accounting, unlike the blocked
QR/SVD in the default Direct Shared Global policy. Its ideal spectral interpretation does
not remove the numerical limitations stated above.

## Guarantees, empirical choices and contribution

| Statement | Scope |
|:--|:--|
| Local projection identity and spatial-factor error transfer | Exact-arithmetic identities under the displayed orthogonality conditions. |
| Stacked local-plus-shared bound | Conditional on each actual shared residual satisfying its threshold. |
| Small-SVD optimality | For the projected matrix or residual being decomposed, not the entire completed streaming construction. |
| Final shared rank is globally minimal | Not established; saved old coefficients are not refitted, and profile order can matter. |
| A configured local rank or shared tolerance certifies total H error | Not established; evaluate the original H residual of the final factors. |
| Lower memory or faster reconstruction | Implementation/workload properties requiring matched-accuracy measurements. |

Incremental Shared merges weighted spatial factors as each readout
becomes available. It avoids storing all local spatial matrices at once.
[Direct Shared](/theory/joint-adaptive-low-rank#method-contribution-and-related-work)
builds the shared factors directly from sampled phase values. Both methods
use the same Fourier trajectory and shared-basis operator after construction.

## From H error to encoding and reconstruction error

For the point-voxel model, stack actual time rows as $u$ and write the exact
multi-coil encoding entry as a unit-modulus Fourier/temporal phase times
$C_{vc}H_{uv}/\sqrt{N_v}$. If $\Delta H=\widehat H-H$ and
$\Delta A=\widehat A-A$, then for raw weights $w_{uc}$,

$$
\|W\Delta A\|_F^2
=\frac{1}{N_v}\sum_{u,v}|\Delta H_{uv}|^2
\sum_c|w_{uc}|^2|C_{vc}|^2.
$$

On the benchmark branch, the optional `encoding_weights` in
[`recon_HOOp`](/reference/recon-hoop) supply a factor $f_u$ shared by all coils.
The default is $f_u=1$.
Each row's contribution to the squared encoding error is then multiplied by
$|f_u|^2$. Equivalently, replace $w_{uc}$ by $w_{uc}f_u$ in the formula above.
The measured data retain the original weights.

Thus a global H tolerance is an unweighted average, whereas encoding error
depends on coil sensitivities and row weights. With $|w_{uc}f_u|=1$ and
$\sum_c|C_{vc}|^2=1$ at every voxel, relative encoding Frobenius error equals
$e_H$ for exact Fourier encoding. This equality does not include NFFT error
or imply the same relative error on every object or ROI.

An illustrative inverse-problem bound makes the remaining dependence explicit.
Consider converged linear Tikhonov solutions minimizing
$\|Bx-d\|_2^2+\lambda\|x\|_2^2$, with the same $d=Wy$ and $\lambda>0$:
$x$ uses $B=WA$, and $\widehat x$ uses $\widehat B=B+\Delta B$.
When present, the row factors are included in both $A$ and $\widehat A$.
Defining $r=d-Bx$, the normal equations give

$$
\widehat x-x=(\widehat B^H\widehat B+\lambda I)^{-1}
\left[\Delta B^Hr-\widehat B^H\Delta Bx\right].
$$

Consequently

$$
\|\widehat x-x\|_2\leq
\frac{\|\Delta B\|_2}{\sigma_{\min}(\widehat B)^2+\lambda}
\left(\|r\|_2+\|\widehat B\|_2\|x\|_2\right).
$$

Here $\sigma_{\min}(B)=\inf_{\|z\|_2=1}\|Bz\|_2$ is defined over the
entire chosen image domain. It is zero when B has a nullspace, including
masked-out coordinates if the full grid is retained; it is not the smallest
nonzero singular value of a rectangular matrix. Directly from the triangle
inequality,

$$
\sigma_{\min}(\widehat B)
\geq\max\{\sigma_{\min}(B)-\|\Delta B\|_2,0\}.
$$

Thus the denominator is always at least $\lambda$, with a stronger lower
bound only when the original operator and perturbation justify it.
The encoding Frobenius bound controls $\|\Delta B\|_2$ through
$\|\Delta B\|_2\leq\|\Delta B\|_F$.

This identity follows by subtracting the two normal systems. It illustrates
dependence on conditioning, regularization, the data residual and weighted
operator error. It is not a guarantee for arbitrary regularizers or singular
unregularized systems. A finite CG output has the additional error to its own
converged solution. NFFT, low-rank and iterative errors must therefore be
validated separately; $e_H\leq\epsilon_H$ does not imply an image error below
$\epsilon_H$.

## Parameter interpretation

For the default rSVD construction:

| Parameter | Stage | Meaning |
|:--|:--|:--|
| `method` | Construction | Per-readout, Incremental Shared, or Direct Shared factors. |
| `L_rank` | Local rSVD | Fixed retained rank $L$ per dynamic. |
| `rsvd_oversample` | Local rSVD | Additional sketch columns; $L+p\leq\min(N_t,N_v)$. |
| `rsvd_seed` | Local rSVD | Base seed; backend and partition also determine the actual sketch. |
| `rsvd_finalize` | Local rSVD | Direct SVD or projected Gram finalization. |
| `rsvd_backend` | Local products | Chunked products or fused kernels; internal 16-column batches do not cap total rank. |
| `shared_basis_tol` | Incremental merge | Residual tolerance relative to retained local energy $\eta_i$. |
| `shared_rank_max` | Incremental merge | Cap on accumulated rank $R_0$ before optional recompression. |
| `shared_noadd_check` | Incremental merge | Optional guarded residual-energy check; default `false`. |
| `global_basis_tol` | Final recompression | Additional error relative to the completed representation. Defaults to `nothing`. |
| `global_basis_rank` | Final recompression | Fix $R$ in $1,\ldots,R_0$ as an alternative to `global_basis_tol`. |
| `normal_distribution` | Execution | Select single, channel, rank, or independent-readout execution. |
| `normal_sample_batch_size` | Rank execution | Bound sample batches, not total memory; default `12_000_000`. |

The local rank $L$ and final shared rank $R$ describe different approximations. $L$ controls the per-dynamic rSVD truncation, whereas $R_0$ is accumulated by incremental sharing and optional recompression
can reduce it to $R\leq R_0$. The final $R$ may still be smaller than, equal
to, or larger than $L$.

Use the [API reference](/reference/highorderlowrankop) for exact defaults and
supported combinations, and the [multi-GPU guide](/guide/multi-gpu) for runnable
configuration. Approximation and adjoint checks should use a tractable explicit
or directly constructed reference with the same mask and phase conventions.
Validation methodology is described separately in
[Scientific validation strategy](/guide/validation).

## Validation scope

Regression tests assess consistency of phase sign, coordinate convention, NFFT node mapping, centring, normalization, masking, data layout, and adjointness on tractable problems. These tests establish implementation consistency but do not constitute an independent physical reference. Validation of absolute physical accuracy requires independent simulation or measured reference data.
