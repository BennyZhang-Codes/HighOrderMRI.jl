# Reconstruction overview

A receive coil records a sequence of complex samples called a **readout**.
Each sample mixes signals from voxels across the image. The scanner changes
that mixture by changing the magnetic field. In this package, all readouts
of a reconstruction describe the same unknown image.

## How a field changes the signal

Consider one voxel whose resonance frequency is 50 Hz above the reference.
After 5 ms, the extra phase is $50\times 0.005 = 0.25$ cycles. With the
package's [positive phase convention](/theory/encoding-model#signal-model),
the voxel's contribution is multiplied by
$\exp(\mathrm{i}2\pi\,0.25)=\mathrm{i}$. Its magnitude stays the same,
but its phase relative to the other voxels changes.

The first-order field determines the **k-space trajectory**, the sequence
of spatial frequencies sampled during the readout. Static off-resonance
and higher-order fields add spatially varying phase. The encoding operator
accounts for these effects when it predicts each coil's samples.

## From samples to an image

| Operation | Julia expression | What it gives you |
| --- | --- | --- |
| Forward | `op * vec(image)` | Predicted samples for an image, stacked by coil. |
| Adjoint | `adjoint(op) * vec(data)` | A backprojection of the data. It can still contain blur or aliasing. |
| Reconstruction | `recon_HOOp(op, data, weight, params)` | An iterative estimate of the image that fits the weighted data with the chosen regularization. |

[Run these steps on the CPU](/getting-started) with a known image and one coil.

## Prepare the inputs

The analogue-to-digital converter (ADC) samples the receive signal.
A field camera can record on a different time grid. You can also
predict field changes with a gradient impulse response function (GIRF).
[Align the clocks and interpolate](/guide/field-preprocessing) so each
data sample has the appropriate accumulated phase.

| Input | What to check before reconstruction |
| --- | --- |
| Complex samples | Keep the data and field coefficients in the same sample order. In the [data array](/theory/encoding-model#array-layout), samples vary fastest, followed by readouts and coils. |
| ADC times | Use seconds for a field map in Hz. Keep acquisition gaps and identify the time origin of the static phase. |
| Dynamic coefficients | Check the units and channel order of the [field coefficients](/guide/field-preprocessing) and whether the zeroth-order phase has already been removed. |
| Spatial maps | The coil sensitivity maps (CSM) and static off-resonance map must match the [coordinate frame](/theory/coordinate-systems), voxel centres and mask of the image. Apply any [coil transform](/guide/coil-compression) to the data and the sensitivity maps together. |
| Sample weights | Identify what they represent. `recon_HOOp` takes the multipliers applied to the residual. [Density compensation](/reference/sampling-density) supplies square-root weights. |

## Core components

### Dynamic field encoding

A field expansion through third order has 16 rows. The first gives a
spatially uniform phase. Rows 2–4 specify the trajectory and rows 5–16
describe quadratic and cubic fields. A nine-row expansion ends at second
order. Include [concomitant phase](/theory/encoding-model#optional-concomitant-phase)
separately only if it is absent from the other terms.

### Explicit implementations

[Explicit](/guide/explicit) evaluates the selected phase at each sample
and voxel. Start with Array for small reference problems. On CUDA,
direct kernels sum the contributions as they go. GEMM can reuse a block
of phase values between the forward and adjoint passes of a normal product.

### Low-rank acceleration

[LowRank](/guide/low-rank) uses a nonuniform FFT for the first-order
terms on the active axes. In 2D the through-plane term stays in the
residual. The operator approximates the remaining complex modulation
by products of temporal and spatial factors. [Choose a construction
method](/guide/operators#implementations) before choosing a
[GPU decomposition](/guide/multi-gpu).

### Validation strategy

Check what the error measures. For example, a W-CUR tolerance of
`epsilon_H=0.01` targets a 1% relative error in the **sampled complex
modulation**. The [image error](/guide/validation#reconstruction-metrics)
requires a separate comparison with a reference image.

First compare predicted samples and adjoint images for a common input.
Then solve with the same weights, regularization and stopping rule.
[Validation](/guide/validation) separates errors in the phase factors,
Fourier interpolation, encoding products and reconstructed image.
To evaluate an individual field order, use the
[controlled comparison](/guide/reconstruction-protocol#isolate-one-field-order-at-a-time).
