# Reconstruction conventions

When comparing reconstructions, keep the encoding conventions, data
preparation and solver settings fixed except for the quantity under study.
See [symbols and notation](/theory/symbols) and the [encoding model](/theory/encoding-model)
for definitions.

## Encoding model

The forward operator uses $\exp(+\mathrm{i}2\pi\Phi)$ with $\Phi$ in
cycles. The adjoint conjugates the phase factor and the coil sensitivities.
Both operators use the same normalization, $1/\sqrt{N_v}$, where $N_v$ is
the number of masked voxels.

In 2D the NFFT handles the in-plane Fourier terms. LowRank includes
$k_z z$ in the residual phase. In 3D the NFFT handles all three axes.

`recon_terms` selects the solid-harmonic rows in `kspha`. The separate
`concomitant` argument takes [integrated coefficients](/theory/encoding-model#optional-concomitant-phase).
The operator includes any supplied concomitant terms regardless of the selected orders.

## Spatial grid

Register the field map, mask and coil sensitivities to the reconstruction grid. The default axis $a$ of length $N_a$ and spacing $\Delta_a$ has voxel centres

$$
r_{a,n}=\left(n-\frac{N_a+1}{2}\right)\Delta_a,\qquad n=1,\ldots,N_a.
$$

Odd grids include zero and even grids use symmetric half-integer offsets.
LowRank assumes a centred Cartesian lattice on the NFFT axes. For an
off-centre or oblique acquisition, check the [change of coordinates](/theory/coordinate-systems)
before comparing operators. Geometry export and resampling have additional
[implementation limits](/reference/geometry).

## Solid-harmonic term order

Use the [documented row order](/theory/encoding-model#solid-harmonic-basis-order)
for `kspha`. Row 1 gives the uniform phase. Rows 2–4 correspond to x, y
and z. Each coefficient multiplied by its spatial polynomial gives phase
in cycles. For a field map in Hz, supply times in seconds. Convert gradient
waveforms to frequency units before integration.

## Input shapes and vector ordering

| Operator/input | Layout |
| --- | --- |
| Explicit `kspha`, `times` | `(nTerm,nSam)`, `(nSam,)` |
| LowRank `kspha`, `times` | `(nTerm,nSam,nDyn)`, `(nSam,nDyn)` |
| LowRank data | `(nSam,nDyn,nCha)` |
| LowRank vector output | Samples vary fastest, then readouts, then coils. |

`nDyn` counts readouts, indexed by $i$ in the equations. The interpolation
routine stores field terms in columns and the encoding operators store them
in rows. Check the [array layout](/guide/field-preprocessing#interpolation-to-adc-times)
when moving between the two.

## Reconstruction-term selection

First identify the uniform phase still present in the data after any
scanner correction. Under the positive forward convention, there are two
equivalent ways to account for a residual $k_0(t)$ in cycles.

- Keep the data and include $k_0(t)$ in row 1 of `kspha` with the first
  digit of `recon_terms` set to `1`.
- Multiply every coil sample by $\exp(-\mathrm{i}2\pi k_0(t))$ and set the
  first digit to `0`. Skip the multiplication if that phase was already
  removed.

Record which convention you use, including any [phase from an origin shift](/theory/coordinate-systems#transforming-the-coefficients).
If you keep the data unchanged, compare operators with the same uniform
phase. If you demodulate, use the same demodulated samples for every row
of the following comparison.

### Isolate one field order at a time

This example assumes complete zeroth-order demodulation. Put the measured
or predicted coefficients in `kspha` and pass a distinct three-row
`k_nominal` in the same sample order. Its shape is `(3,nSam)` for Explicit
and `(3,nSam,nDyn)` for LowRank, even for one readout. Each step changes
one polynomial order in the reconstruction frame.

| Included dynamic terms | 9 rows | 16 rows |
| --- | --- | --- |
| Nominal trajectory only | `"000"` | `"0000"` |
| Measured or predicted first order | `"010"` | `"0100"` |
| Add second order | `"011"` | `"0110"` |
| Add third order | — | `"0111"` |

The second digit `0` substitutes `k_nominal` for rows 2–4. Its default
is a copy of those same rows, so omitting `k_nominal` would make the first
two conditions identical. If row 1 stays in the model, change the **first**
digit to `1` throughout.

Hold `times`, `fieldmap`, `concomitant`, the mask, coil maps, data weights
and solver settings fixed. To isolate static off-resonance, compare a zero
map with the measured map at one fixed setting. To isolate an independent
[concomitant contribution](/theory/encoding-model#optional-concomitant-phase),
compare `nothing` with the supplied coefficients. Neither contribution is
controlled by `recon_terms`. If a [change of frame](/theory/coordinate-systems#transforming-the-coefficients)
mixed polynomial orders, isolating a physical field source requires
recomputing all its contributions, including any uniform demodulation.

## NFFT convention

The physical Fourier coefficient is scaled by voxel spacing and negated to match the package's positive-phase model through the NFFT's negative-exponent convention. Even-axis centring corrections are part of the implementation. See the [encoding derivation](/theory/encoding-model#nfft-sign-and-centring).

## Weights and regularization

`recon_HOOp` takes raw sample weights $W$. Its data term is

$$
\lVert W(Ax-y)\rVert_2^2,
$$

with normal $A^H W^H W A$. `samplingDensity` returns square-root density weights. Do not square these again before passing them to the reconstruction wrapper. For [optimized normals](/guide/reconstruction#density-weighting) pass the diagonal of $W^H W$ to `normalOperator(op, D)`. The [Explicit CUDA helper](/reference/explicit-cuda#weighted-normal) `explicit_gpu_normal` accepts the original multipliers.

State which trajectory supplied the weights. Recomputing weights for
each trajectory also changes the data term, so report that comparison
separately. The unregularized normal is positive semidefinite. Positive
definiteness and a unique solution require additional rank or regularization
conditions. Keep image-domain phase or intensity alignment separate from raw
complex reconstruction error.

## Reproducibility and interpretation

Record the code revision, data preparation, units, coordinate transformations, mask, coil transform, weights, solver settings and LowRank approximation parameters. Apply a fitted coil transform consistently to data and CSM. A lower residual or a visually different image does not independently prove a more accurate physical model; use the [validation guide](/guide/validation).
