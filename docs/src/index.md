---
layout: home
reconstructionFlow: true

title: HighOrderMRI.jl
titleTemplate: false

description: GPU-accelerated Cartesian and non-Cartesian MRI reconstruction with dynamic high-order field encoding.

hero:
  name: HighOrderMRI.jl
  text: Higher-order MRI <span>reconstruction</span>
  tagline: Reconstruct Cartesian and non-Cartesian MRI data in Julia. Account for static off-resonance and time-varying fields up to third order.
  actions:
    - theme: brand
      text: Get started
      link: /getting-started
    - theme: alt
      text: Encoding model
      link: /theory/encoding-model

features:
  - title: Prepare the fields
    details: Convert measurements or GIRF predictions to phase coefficients.
    link: /guide/field-preprocessing
  - title: Explicit
    details: Evaluate the full phase with Array, direct CUDA kernels or GEMM.
    link: /guide/explicit
  - title: LowRank
    details: Compare Per-readout, Incremental Shared and Direct Shared.
    link: /guide/low-rank
  - title: Reconstruct an image
    details: Apply sample weights, solve for the image and check the residual.
    link: /guide/reconstruction
---

## One signal model, two ways to evaluate it {#common-signal-model-alternative-numerical-implementations}

For sample $j$ in readout $i$, the predicted signal in coil $c$ sums contributions from all
$N_v$ voxels in the mask. Each contribution depends on the complex image
value $m_v$, the receive sensitivity $C_{vc}$ and the accumulated phase
$\Phi_{jiv}$ in cycles.

The common signal model is:

$$
y_{jic}
=
\frac{1}{\sqrt{N_v}}
\sum_{v=1}^{N_v}
m_v C_{vc}\exp\!\left(\mathrm{i}2\pi\Phi_{jiv}\right).
$$

| Constructor | Encoding | Options |
|:--|:--|:--|
| `HighOrderExplicitOp` | Direct phase evaluation | [Array, Direct kernel or GEMM](/guide/explicit) |
| `HighOrderLowRankOp` | NUFFT and low-rank modulation | [Per-readout, Incremental Shared or Direct Shared](/guide/low-rank) |

Explicit defaults to Array and LowRank to Incremental Shared. When
evaluating LowRank accuracy, check the phase approximation and NUFFT
interpolation separately.

::: info Research software
Numerical tests check the implementation. To assess the model for a
particular acquisition, see [physical validation](/guide/validation#end-to-end-physical-validation)
and [reconstruction conventions](/guide/reconstruction-protocol).
:::

## Where to start {#suggested-reading-order}

- **First reconstruction.** Run the [CPU example](/getting-started), then
  follow the [reconstruction workflow](/guide/reconstruction) to apply
  sample weights and check the solver residual.
- **Working with acquired data.** Check [coordinates and phase](/theory/coordinate-systems)
  and [ADC timing](/guide/field-preprocessing) before building the operator.
- **Comparing methods.** Select an [encoding method](/guide/operators),
  choose a [reference](/guide/validation) and measure [runtime and memory use](/guide/performance)
  under the same conditions.
