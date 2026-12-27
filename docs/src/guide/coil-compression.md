<script setup>
import CoilCompressionFigure from '../.vitepress/theme/CoilCompressionFigure.vue'
</script>

# Coil compression

Coil compression is applied as an operator-independent preprocessing step. HighOrderMRI uses one right-side linear transform for both acquired data and coil-sensitivity maps so that the compressed data remain consistent with the same encoding model.

The current implementation performs global SVD/PCA coil compression, optionally after receive-noise whitening. This corresponds to the global software/array-compression family described previously. [[12]](/references#ref-12) [[13]](/references#ref-13) The implementation does not perform spatially varying geometric-decomposition coil compression (GCC).

## Method overview

<CoilCompressionFigure />

**Figure 1. The same virtual coils in the data and sensitivity maps.**
Each strip represents a coil. With noise whitening, $W_n$ accounts for
the receive-noise covariance. Without it, $W_n=I$. The first $N_c$ right
singular vectors determine the virtual coils. Apply the fitted transform
along the coil axis of both arrays, even when the fit uses only a subset
of the acquired data.

## Complete CPU example

This synthetic example demonstrates covariance estimation, fitting, and the
same transform on data and sensitivity maps. Real noise samples must represent
the receiver conditions of the acquisition.

```julia
using HighOrderMRI, Random, LinearAlgebra

rng = MersenneTwister(21)
noise = randn(rng, ComplexF64, 256, 4)
data = randn(rng, ComplexF64, 128, 4)
csm = ones(ComplexF64, 8, 8, 1, 4)
covariance = estimate_noise_covariance(noise; coil_dim=2)
transform = fit_coil_compression(data; coil_dim=2,
    n_virtual_coils=2, noise_covariance=covariance)
data_cc = apply_coil_compression(data, transform; coil_dim=2)
csm_cc = apply_coil_compression(csm, transform; coil_dim=4)
@assert size(data_cc) == (128, 2)
@assert size(csm_cc) == (8, 8, 1, 2)
C = transform.compression_matrix
@assert isapprox(C' * covariance * C, Matrix{ComplexF64}(I, 2, 2))
```

Fit and application copy inputs to CPU arrays. After this step, transfer the
compressed data and maps as required by the chosen encoding backend.

## Workflow

When representative noise-only data are available, estimate the receive-noise covariance with [`estimate_noise_covariance`](/reference/estimate-noise-covariance):

```julia
noise_covariance = estimate_noise_covariance(
    noise_data;
    coil_dim=2,
)
```

For matched dwell times and receiver bandwidths, set `prewhitening_scale=1`. Otherwise, compute the corresponding factor with [`noise_prewhitening_scale_factor`](/reference/noise-prewhitening-scale):

```julia
prewhitening_scale = noise_prewhitening_scale_factor(
    acquisition_dwell_time,
    noise_dwell_time;
    receiver_bandwidth_ratio=noise_receiver_bandwidth_ratio,
)
```

One transform can then be fitted and applied to both acquired data and coil-sensitivity maps using [`compress_coils`](/reference/compress-coils):

```julia
data_cc, csm_cc, coil_transform = compress_coils(
    data_matrix,
    csm;
    data_coil_dim=2,
    csm_coil_dim=ndims(csm),
    n_virtual_coils=10,
    noise_covariance,
    prewhitening_scale_factor=prewhitening_scale,
)
```

Use `data_cc` in `recon_HOOp` and `csm_cc` when constructing `HighOrderExplicitOp` or `HighOrderLowRankOp`. No compression-specific mode is required in the encoding operator; the number of receive channels is inferred from the supplied coil-sensitivity maps.

## Receive-noise whitening

Let $N_{\mathrm{in}}$ count the original coils. Stack $M$ noise observations
as rows of $Z\in\mathbb C^{M\times N_{\mathrm{in}}}$. By default,
`estimate_noise_covariance` subtracts each column mean to get $Z_0$ and
estimates the complex covariance as

$$
\Psi_{\mathrm{noise}}=\frac{Z_0^H Z_0}{M-1}.
$$

With `center=false`, the estimator assumes zero mean and uses $Z^H Z/M$.
The conjugate acts on the first channel index because each observation
is a row. Check this convention for externally supplied complex covariance
matrices. Whitening requires positive definiteness. For centred data this
requires at least $N_{\mathrm{in}}+1$ observations and full column rank of $Z_0$.

Receive-noise whitening accounts for correlated channel noise before the compression subspace is fitted. [[14]](/references#ref-14)

When the noise and acquisition sampling conditions differ, HighOrderMRI uses the dimensionless scale

$$
s
=
\frac{T_{\mathrm{acq}}}{T_{\mathrm{noise}}}
R_{\mathrm{BW}},
$$

and defines the effective acquisition covariance as

$$
\Psi_{\mathrm{acq}}
=
\frac{\Psi_{\mathrm{noise}}}{s}.
$$

A right whitening matrix $W_n$ is constructed such that

$$
W_n^H\Psi_{\mathrm{acq}}W_n
=
I.
$$

If the covariance is represented by the upper Cholesky factor

$$
\Psi_{\mathrm{noise}}
=
U_\Psi^H U_\Psi,
$$

then the implemented right whitening matrix is

$$
W_n
=
\sqrt{s}\,U_\Psi^{-1}.
$$

The notation $W_n$ distinguishes receive-noise whitening from the reconstruction weighting operator $W$ used in expressions such as $A^H W^H W A$.

## Global SVD compression

Let $Y_{\mathrm{cal}}$ have one row per calibration observation and one
column per input coil. The implementation factorizes the whitened matrix
without subtracting a calibration mean,

$$
Y_{\mathrm{cal}} W_n
=
U\Sigma V^H.
$$

For $N_c$ virtual coils, let $V_{N_c}$ contain the first $N_c$ right
singular vectors. The combined transform is

$$
T_{\mathrm{cc}}=W_n V_{N_c}\in\mathbb C^{N_{\mathrm{in}}\times N_c}.
$$

Apply this transform to measured data and coil-sensitivity maps,

$$
Y_{\mathrm{cc}}=Y_{\mathrm{in}}T_{\mathrm{cc}},
\qquad
C_{\mathrm{cc}}=C_{\mathrm{in}}T_{\mathrm{cc}},
$$

where $Y_{\mathrm{in}}$ and $C_{\mathrm{in}}$ have one row per ADC sample
and voxel, respectively. Each virtual channel therefore has the same
linear combination of physical coils in its data and sensitivity map.
The compressed covariance satisfies

$$
T_{\mathrm{cc}}^H\Psi_{\mathrm{acq}}T_{\mathrm{cc}}=I_{N_c}.
$$

Projecting $Y_{\mathrm{cal}}W_n$ onto the retained right singular subspace
minimizes the Frobenius error among approximations of rank at most $N_c$
to this **whitened calibration matrix**. [[5]](/references#ref-5) This result does not imply a general optimum for parallel-imaging g-factor, arbitrary k-space sampling, or spatially varying coil-compression models.

## Calibration-region fitting

The compression transform may be estimated from a calibration subset and subsequently applied to the full acquisition using [`fit_coil_compression`](/reference/fit-coil-compression) and [`apply_coil_compression`](/reference/apply-coil-compression):

```julia
coil_transform = fit_coil_compression(
    @view(data_matrix[calibration_samples, :]);
    coil_dim=2,
    energy_threshold=0.99,
    noise_covariance,
    prewhitening_scale_factor=prewhitening_scale,
)

data_cc = apply_coil_compression(
    data_matrix,
    coil_transform;
    coil_dim=2,
)

csm_cc = apply_coil_compression(
    csm,
    coil_transform;
    coil_dim=ndims(csm),
)
```

Specify exactly one of `n_virtual_coils` and `energy_threshold`. An energy threshold describes the fraction of squared singular-value energy retained in the fitted calibration matrix; it is not an image-accuracy criterion.

For controlled comparisons, the fitted transform should be held fixed across reconstruction conditions. Report the retained virtual-coil count and `retained_energy`. When `noise_covariance` is supplied, the reported retained energy refers to the whitened calibration matrix.

## Absence of a noise prescan

If `noise_covariance` is omitted, leave `prewhitening_scale_factor` at
one. The procedure assumes identity covariance and reduces to conventional
global PCA/SVD compression. This case should not be described as noise-optimal when receive-channel noise is correlated.

`estimate_noise_covariance` expects noise-only data acquired with channel ordering and receiver gains compatible with the MRI acquisition. If the noise scan and MRI acquisition use different dwell times or effective receiver bandwidths, use `noise_prewhitening_scale_factor` to calculate the `prewhitening_scale_factor` keyword value. The covariance must be positive definite; otherwise additional noise observations or an explicitly defined covariance-regularization procedure are required.

Density compensation is unrelated to receive-noise covariance estimation and should not be applied before estimating the covariance.

## Relation to geometric-decomposition coil compression

Geometric-decomposition coil compression (GCC) uses spatially varying, aligned compression matrices along a nonsubsampled Cartesian dimension and can retain coil sensitivity more efficiently than a single global transform in the acquisition geometries for which it was designed. [[15]](/references#ref-15)

In HighOrderMRI, apply **global SVD/PCA coil compression** before operator
construction. The operator receives the compressed sensitivity maps and
`recon_HOOp` receives the compressed data. This works for Cartesian and
non-Cartesian samples. A GCC implementation would require a separate hybrid-space/operator treatment and independent validation.

## Reporting

For a methods or performance study, report:

- the source and extent of the calibration data;
- whether receive-noise covariance was used;
- noise/acquisition dwell times and receiver-bandwidth scaling, when applicable;
- virtual-coil count or retained-energy threshold;
- final retained energy;
- confirmation that the same transform was applied to acquired data and coil-sensitivity maps;
- confirmation that the fitted transform was held fixed across compared encoding operators.
