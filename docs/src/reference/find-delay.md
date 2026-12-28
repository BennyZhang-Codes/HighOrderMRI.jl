# `FindDelay`

`FindDelay` estimates the delay between the MRI readout and a measured or
predicted field record for a 2D acquisition. It alternates between image
reconstruction and delay estimation. The algorithm follows Dubovan and
Baron [[8]](/references#ref-8).
HighOrderMRI uses density weighting for the image update and an
acceleration factor for the delay update.

The estimator returns one delay for the acquisition. See
[field preprocessing and synchronization](/guide/field-preprocessing#model-based-delay-estimation)
for the update equation.

## Prepare a CPU call

Use seconds for the ADC times, coefficient interval and temporal offsets when the static field map is in Hz. Check the coefficient order, phase units and coil ordering before estimating a delay; a timing adjustment cannot correct incompatible encoding conventions.

This first block is self-contained. It prepares a CPU configuration without running the delay-estimation loop:

```julia
using HighOrderMRI
using RegularizedLeastSquares: CGNR, L2Regularization

T = Float32
# Example tolerance: 0.005 μs expressed in seconds; choose it for your data.
delay_tolerance = T(5e-9)
delay_options = (
    arrayType=Array,
    solver=CGNR,
    reg=L2Regularization(zero(T)),
    Δτ_min=delay_tolerance,
    iter_max=10,
)
```

The call below assumes a 2D `Float32` grid, CPU arrays of matching
precision and a field record with **nine coefficient columns**. Keep the
receive channels in the same order in `data` and `csm`.

```julia
τ = FindDelay(
    grid,
    data,
    field_coefficients,
    adc_times,
    start_time,
    field_dt;
    csm,
    fieldmap,
    recon_terms="111",
    delay_options...,
)
```

With inputs in seconds, the returned `τ` is in seconds. Use
`InterpTrajTime(field_coefficients, field_dt, start_time + τ, adc_times)`
with the same interpolation method used during estimation.
Keep `adc_times` unchanged in the static field-map phase. Supply explicit
timestamps whenever the first ADC time is nonzero, the two dwell times differ
or the acquisition contains gaps. See [ADC timing in EPI](/guide/field-preprocessing#adc-timing-in-epi).

::: warning Selecting field orders
`FindDelay` differentiates all columns of `field_coefficients` before the
operator applies `recon_terms` to the forward phase. To exclude an order
from both, zero its columns in a copy of the input before estimation.
In the nine-column example, set columns 5–9 to zero to keep only the
uniform phase and first-order trajectory. Supply that trajectory in
columns 2–4. The estimator has no separate `k_nominal` argument. See the [derivative check](/guide/field-preprocessing#model-based-delay-estimation).
:::

::: warning Check convergence before interpreting the result
The estimator [computes density weights](/guide/field-preprocessing#model-based-delay-estimation)
without per-axis voxel spacing, which can affect anisotropic grids.
The current implementation has no outer-iteration limit. `iter_max` limits each image reconstruction, so reducing it does not bound the complete delay search. Evaluate the timing estimate on data with an independent alignment reference, and check that shifted ADC times remain inside the measured field interval. The scalar result does not include a success flag.
:::

Set `Δτ_min` in the same units and floating-point type as the input times.
The default is a Float64 literal and can cause a type error for Float32
inputs. The log labels `τ/dt` and `Δτ/dt` as microseconds, although both
values count field sampling intervals.

## API

<!--@include: ../../.generated/api/find-delay.md-->
