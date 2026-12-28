# HighOrderMRI.jl

[![Julia 1.12](https://img.shields.io/badge/Julia-1.12-9558B2?logo=julia&logoColor=white)](https://julialang.org/downloads/)
[![CI](https://github.com/BennyZhang-Codes/HighOrderMRI.jl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BennyZhang-Codes/HighOrderMRI.jl/actions/workflows/ci.yml)
[![Docs dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://bennyzhang-codes.github.io/HighOrderMRI.jl/dev/)
[![Docs stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://bennyzhang-codes.github.io/HighOrderMRI.jl/stable/)

HighOrderMRI.jl is a Julia toolbox for MRI reconstruction with measured or
predicted dynamic higher-order fields. It builds on the higher-order
reconstruction module originally developed in
[DataStitching](https://github.com/BennyZhang-Codes/DataStitching), a toolbox for
dynamic field monitoring with NMR probes. It provides Explicit and LowRank
encoding operators for 2D and 3D MRI reconstruction with simultaneous
off-resonance and higher-order phase correction.

## Features

```text
Explicit — HighOrderExplicitOp
├── Array (CPU / GPU)
└── CUDA acceleration
    ├── Direct kernel
    └── GEMM and phase-reuse

LowRank — HighOrderLowRankOp
├── Per-readout
├── Incremental Shared (default)
└── Direct Shared
    ├── Per-readout strategy
    └── Global strategy
        ├── Default policy
        ├── Dual Region
        └── Weighted CUR
```

## Installation

Use Julia 1.12 or later. Clone the complete repository so Julia can find
the local `MRIGeometry` package.

```bash
git clone https://github.com/BennyZhang-Codes/HighOrderMRI.jl.git
cd HighOrderMRI.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Quick start

Run the [Weighted CUR example](demo/WeightedCUR.jl) on the CPU from the
repository root.

```bash
julia --project=. demo/WeightedCUR.jl cpu
```

The example builds two operators from synthetic 3D data, one with an
adaptive rank and dense factors, the other with a fixed rank and Packed24
storage. It applies the forward and weighted normal operators and reports
the rank and sampled phase errors for the full mask and the high-offset ROI.

Select [Weighted CUR](docs/src/guide/weighted-cur.md) with
`method=:direct_shared`, `strategy=:global` and `policy=:weighted_cur`.
For a complete iterative reconstruction, see the
[CPU example with `recon_HOOp`](docs/src/reference/recon-hoop.md#example).

CUDA execution requires a functional [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl)
installation. Start Julia with `--threads=auto` for
[multi-GPU execution](docs/src/guide/multi-gpu.md).

## Reconstruction and field processing

- Expanded signal encoding with real solid-harmonic terms through third order
  and optional concomitant-field phase terms.
- 2D and 3D parallel imaging with static off-resonance correction.
- Single- and multi-GPU CUDA execution for explicit and low-rank operators,
  including distributed low-rank factor construction.
- Global SVD coil compression with optional receive-noise prewhitening,
  using the same transform for data and coil-sensitivity maps.
- Weighted iterative reconstruction through `recon_HOOp`, with solver and
  regularization choices from RegularizedLeastSquares.jl.
- GIRF-based prediction of dynamic field coefficients.
- Model-based field/data synchronization for 2D acquisitions
  ([Dubovan and Baron, 2023](https://doi.org/10.1002/mrm.29460)).

Execution optimizations remain opt-in.

See the [algorithm overview](docs/src/guide/operators.md),
[Explicit implementations](docs/src/guide/explicit.md), and
[LowRank methods](docs/src/guide/low-rank.md) for selection, parameters,
and execution. The [documentation site](https://bennyzhang-codes.github.io/HighOrderMRI.jl/dev/)
provides the complete guide and API reference.

## Demo

The [2D Weighted CUR demo](demo/WeightedCUR2D.jl) reads the measured data
with MAT.jl. The EPI example also uses NonuniformFFTs.jl because some
measured nodes fall outside the range accepted by NFFT.jl on the CPU.
Install the demo dependencies in your shared Julia environment if needed.

```bash
julia --project=@v#.# -e 'using Pkg; Pkg.add("MAT")'
julia --project=. demo/WeightedCUR2D.jl Spiral cpu
julia --project=@v#.# -e 'using Pkg; Pkg.add(name="NonuniformFFTs", version="0.9.6")'
julia --project=. demo/WeightedCUR2D.jl EPI cpu
```

The script saves the complex image and a magnitude preview in `results/`.
Replace `cpu` with a CUDA device ID or a comma-separated list of IDs.
Both acquisitions are single-shot. The spiral example selects the rank
automatically. For the bundled EPI data, automatic selection at 1% gives
rank 30, which fails the independent phase check. The EPI example uses
rank 33, selected with a 0.75% target on the development samples.
Both examples require the independent phase error to stay within 1%
in the full mask and the high off-resonance region before CG starts.

### Nominal and measured fields

The bundled examples use stored synchronization offsets to interpolate
measured fields and nominal trajectories at the recorded ADC times.
The offsets in these MAT files are in ADC sample intervals. `FindDelay`
returns seconds when its inputs use seconds. See the
[field preparation guide](docs/src/guide/field-preprocessing.md) and
[coordinate conventions](docs/src/theory/coordinate-systems.md).

The demo includes 2D single-shot spiral (7 T, 1 mm in-plane resolution,
approximately 29 ms readout) and 2D single-shot EPI (7 T, 1 mm in-plane
resolution, approximately 40 ms readout) data. It compares a nominal
k-space trajectory with field dynamics measured using a Dynamic Field Camera.
Each pair shows the nominal reconstruction on the left and the measured-field
reconstruction on the right. The two workflows also differ in zeroth-order
phase handling, density weights and display scaling. To assess individual
field orders, use a [controlled comparison](docs/src/guide/reconstruction-protocol.md#isolate-one-field-order-at-a-time).

<table>
  <tr>
    <th colspan="4" style="text-align:center">2D Spiral (left) & 2D EPI (right)</th>
  </tr>
  <tr>
    <td><img src="demo/result/7T_2D_Spiral_1p0_200_r4_Nominal.png" width="250"/></td>
    <td><img src="demo/result/7T_2D_Spiral_1p0_200_r4_Measured.png" width="250"/></td>
    <td><img src="demo/result/7T_2D_EPI_1p0_200_r4_Nominal.png" width="250"/></td>
    <td><img src="demo/result/7T_2D_EPI_1p0_200_r4_Measured.png" width="250"/></td>
  </tr>
</table>

## How to Cite

If you use this package, please cite the original
[DataStitching](https://github.com/BennyZhang-Codes/DataStitching) paper and the
high-order MRI workshop abstract below.

Zhang J, Zhang Z, Zuo Z, Xue R, Zhuo Y, Cushing C, Bratch A, Auerbach E,
Grant A, An J, Ugurbil K, Wu X. Data stitching for dynamic field monitoring
with NMR probes. *Magnetic Resonance in Medicine*. 2026;95(4):1944–1958.
[doi:10.1002/mrm.70164](https://doi.org/10.1002/mrm.70164).

Related workshop abstract:

Zhang J, Jaffray A, Qu S, Cushing C, Xue R, Ugurbil K, Rauscher A, Zhang Z,
Wu X. High Impact Project: A comprehensive open-source framework for high-order
MRI. In: *Proceedings of the 2026 ISMRM Workshop on Data Sampling and Image
Reconstruction*, Sedona, AZ, United States of America.
[Program #302-01-055](https://echo.ismrm.org/abstracts/view/234b9199-c446-4181-ad46-684761459f67).

Related work:

Zhang J, Zhen T, Li S, Zuo Z, Cushing C, An J, Xue R, Zhuo Y, Ugurbil K,
Wu X, Zhang Z. Generalized data stitching for dynamic field monitoring with NMR
probes: improving acquisition efficiency and accuracy. In: *Proceedings of the
2026 ISMRM-ISMRT Annual Meeting and Exhibition*, Cape Town, South Africa.
[Program #605-02-004](https://echo.ismrm.org/abstracts/view/c6ce7146-215e-47e3-beed-12bd0bb2233b).

<details>
<summary>BibTeX</summary>

```bibtex
@article{Zhang2026DataStitching,
  author = {Zhang, Jinyuan and Zhang, Zihao and Zuo, Zhentao and Xue, Rong and Zhuo, Yan and Cushing, Cameron and Bratch, Alexander and Auerbach, Edward and Grant, Andrea and An, Jing and Ugurbil, Kamil and Wu, Xiaoping},
  title = {Data stitching for dynamic field monitoring with {NMR} probes},
  journal = {Magnetic Resonance in Medicine},
  year = {2026},
  month = apr,
  volume = {95},
  number = {4},
  pages = {1944--1958},
  doi = {10.1002/mrm.70164},
  url = {https://doi.org/10.1002/mrm.70164}
}

@inproceedings{Zhang2026HighOrderMRI,
  author = {Zhang, Jinyuan and Jaffray, Alexander and Qu, Shuxian and Cushing, Cameron and Xue, Rong and Ugurbil, Kamil and Rauscher, Alexander and Zhang, Zihao and Wu, Xiaoping},
  title = {High Impact Project: A comprehensive open-source framework for high-order {MRI}},
  booktitle = {2026 {ISMRM} Workshop on Data Sampling and Image Reconstruction},
  year = {2026},
  month = jan,
  address = {Sedona, AZ, United States of America},
  organization = {ISMRM},
  note = {Program Number: 302-01-055},
  url = {https://echo.ismrm.org/abstracts/view/234b9199-c446-4181-ad46-684761459f67}
}

@inproceedings{Zhang2026GeneralizedDataStitching,
  author = {Zhang, Jinyuan and Zhen, Tianxiang and Li, Sisi and Zuo, Zhentao and Cushing, Cameron and An, Jing and Xue, Rong and Zhuo, Yan and Ugurbil, Kamil and Wu, Xiaoping and Zhang, Zihao},
  title = {Generalized data stitching for dynamic field monitoring with {NMR} probes: improving acquisition efficiency and accuracy},
  booktitle = {2026 {ISMRM-ISMRT} Annual Meeting and Exhibition},
  year = {2026},
  month = may,
  address = {Cape Town, South Africa},
  organization = {ISMRM},
  note = {Program Number: 605-02-004},
  url = {https://echo.ismrm.org/abstracts/view/c6ce7146-215e-47e3-beed-12bd0bb2233b}
}
```

</details>

## License

[LICENSE](LICENSE) · [MRIGeometry MIT license](MRIGeometry/LICENSE)
