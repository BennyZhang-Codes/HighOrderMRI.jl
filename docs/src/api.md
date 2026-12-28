# API reference

Use this page to look up arguments, defaults and return types. The
[method comparison](/guide/operators) explains which constructor to use.
See [symbols and notation](/theory/symbols) for units and array dimensions.

<!--@include: ../.generated/api/highordermri.md-->

## Encoding model and operators

- [`Grid` and `basisfunc_spha`](/reference/grid-basis): physical reconstruction grid and real solid-harmonic basis evaluation.
- [`HighOrderExplicitOp`](/reference/highorderexplicitop): choose Array or a CUDA implementation.
- [Explicit Array options](/reference/explicit-array): direct phase evaluation on the CPU or GPU.
- [Explicit CUDA options](/reference/explicit-cuda): choose the Direct kernel or use GEMM with phase reuse.
- [`explicit_gpu_normal`](/reference/explicit-cuda#weighted-normal): form the weighted normal operator from residual multipliers. The [optimized normal](/guide/reconstruction#density-weighting) `normalOperator(op, D)` takes their squared magnitudes.
- [`HighOrderLowRankOp`](/reference/highorderlowrankop): construct a Per-readout, Incremental Shared or Direct Shared operator.

## Reconstruction

- [`recon_HOOp`](/reference/recon-hoop): iterative reconstruction wrapper, raw sample-weight convention, CPU/CUDA input requirements, and backend cleanup.
- [`samplingDensity`](/reference/sampling-density): square-root sampling-density weights for non-Cartesian reconstruction.
- [`CoilCombineSOS`](/reference/coil-combine-sos): root-sum-of-squares combination along the selected coil dimension.

## Coil compression

- [`CoilCompressionTransform`](/reference/coil-compression-transform): fitted linear receive-coil transform.
- [`estimate_noise_covariance`](/reference/estimate-noise-covariance): complex receive-noise covariance estimation.
- [`noise_prewhitening_scale_factor`](/reference/noise-prewhitening-scale): dwell-time / receiver-bandwidth scale factor.
- [`fit_coil_compression`](/reference/fit-coil-compression): fit global SVD or noise-whitened SVD compression.
- [`apply_coil_compression`](/reference/apply-coil-compression): apply a fitted transform along a selected coil dimension.
- [`compress_coils`](/reference/compress-coils): fit one transform and apply it consistently to data and CSM.

## Field prediction and synchronization

- [`GIRFModel`](/reference/girf-model): typed frequency-domain GIRF representation.
- [`apply_girf`](/reference/apply-girf): predict realized field channels from nominal physical gradients.
- [`InterpTrajTime`](/reference/interp-traj-time): interpolate trajectory and field coefficients onto a specified time grid.
- [`FindDelay`](/reference/find-delay): single-acquisition model-based field/data synchronization.
- [`FindDelay_multishot`](/reference/find-delay-multishot): shared-delay estimation for multi-shot data.

## Geometry

- [MRIGeometry](/reference/geometry): physical coordinates, slab handling, resampling and NIfTI export, including current restrictions.

## Metrics and utilities

- [Reconstruction metrics](/reference/image-metrics): raw and aligned complex NRMSE, magnitude NRMSE, SSIM, and compatibility helpers.
- [Array and signal utilities](/reference/utilities): CPU/GPU conversion, trajectory-gradient conversion, resizing, cropping, and factor helpers.
- [Plotting helpers](/reference/plotting): common visualization functions.
- [Resource lifecycle](/reference/resources): explicit cleanup and safe replacement of large low-rank operators.
