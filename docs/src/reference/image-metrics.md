# Reconstruction metrics

Compare images on the same grid with a common mask, intensity scale and
phase convention. Raw complex NRMSE measures amplitude and phase differences.
By default, magnitude metrics discard phase. With `align=true`, they first
fit a complex scalar to the complex images. Spatial phase differences can
therefore change the fitted amplitude and the reported magnitude metric.

## A complete CPU example

The first comparison changes the global scale and phase. The second introduces
a quarter-cycle phase shift in a small region of interest (ROI) without
changing its magnitude.

```julia
using HighOrderMRI

reference = reshape(ComplexF64.(1:256), 16, 16)
reconstruction = (1.2 * cis(0.2)) .* reference
metric_values = (
    raw = raw_complex_nrmse(reconstruction, reference),
    aligned = aligned_complex_nrmse(reconstruction, reference),
    magnitude = magnitude_nrmse(reconstruction, reference),
    ssim = magnitude_ssim(reconstruction, reference),
)
@assert metric_values.raw > 0
@assert metric_values.aligned < 1e-12

roi = falses(size(reference))
roi[7:10, 7:10] .= true
shifted = copy(reference)
shifted[roi] .*= im
roi_error = raw_complex_nrmse(shifted[roi], reference[roi])
@assert roi_error ≈ sqrt(2)
@assert iszero(magnitude_nrmse(shifted, reference))
```

## Regions and alignment

The functions above take `(reconstruction, reference)`. The `HO_*` compatibility
functions take **reference first**. No helper applies a mask internally.

- **NRMSE.** Use the same Boolean mask for both images. Report whole-mask and
  ROI results separately, with the region definition and voxel count. A
  normalized error requires a nonzero reference norm on the selected support.
- **Alignment.** Report the raw error first. If a global scale is justified,
  fit it once over a specified region with `complex_alignment_scale` and pass the
  same `scale` to `aligned_complex_nrmse` for each ROI. Refitting inside the
  shifted ROI above would remove the entire local error. To reuse that
  scale for magnitude metrics, multiply the reconstruction by it and keep
  `align=false`.
- **SSIM.** Retain the image grid. Boolean indexing flattens the ROI and loses
  spatial neighbourhoods. Report the full image or a common rectangular crop,
  including how much background it contains. Zeroing the background still
  includes it in the SSIM windows. `magnitude_ssim` copies both magnitudes to
  the CPU and uses the reference peak for both by default. Record
  `align`, `normalize` and whether SSIM was computed by slice or by volume.

To assess a low-rank approximation, reconstruct the same data with LowRank
and Explicit while keeping the physical model and solver settings fixed. For claims about physical accuracy, state the
[independent reference](/guide/validation#independence-of-the-reference).

## `complex_alignment_scale`

<!--@include: ../../.generated/api/complex-alignment-scale.md-->

## `raw_complex_nrmse`

<!--@include: ../../.generated/api/raw-complex-nrmse.md-->

## `aligned_complex_nrmse`

<!--@include: ../../.generated/api/aligned-complex-nrmse.md-->

## `magnitude_nrmse`

<!--@include: ../../.generated/api/magnitude-nrmse.md-->

## `magnitude_ssim`

<!--@include: ../../.generated/api/magnitude-ssim.md-->

## Compatibility API

These bindings remain available for existing scripts. `HO_img_scale` returns an
aligned image; `complex_alignment_scale` returns the scalar itself.

## `HO_img_scale`

<!--@include: ../../.generated/api/ho-img-scale.md-->

## `HO_MSE`

<!--@include: ../../.generated/api/ho-mse.md-->

## `HO_RMSE`

<!--@include: ../../.generated/api/ho-rmse.md-->

## `HO_NRMSE`

<!--@include: ../../.generated/api/ho-nrmse.md-->

## `HO_SSIM`

<!--@include: ../../.generated/api/ho-ssim.md-->
