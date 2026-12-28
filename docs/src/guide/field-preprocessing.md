<script setup>
import FieldTimingFigure from '../.vitepress/theme/FieldTimingFigure.vue'
</script>

# Field preprocessing and synchronization

Dynamic fields can be measured with a field camera [[6]](/references#ref-6)
or predicted from the prescribed gradients using a gradient impulse
response function (GIRF). The field record and the MRI readout can have
different sampling intervals and time origins.

Each column of `kspha` gives the accumulated phase coefficients for one
k-space sample. If the record contains instantaneous frequencies, integrate
them to obtain phase. Account for any timing offset and
[interpolate the coefficients](#interpolation-to-adc-times) as needed.

## Method overview

<FieldTimingFigure />

**Figure 1. From a field record to an encoding coefficient.**
The two inputs show alternative starting points for one field term.
Integrate a frequency coefficient $f$ in cycles per second, including
the initial moment $k(0)$, or convert unwrapped phase to cycles.
Both retain the spatial units of that term. The dots illustrate linear
interpolation between field samples. A positive offset queries the record
later. If the time grids already coincide, use the coefficients directly.

| Quantity in the record for order $p$ | Preparation for a grid in metres |
| --- | --- |
| Instantaneous field, $\mathrm{T}/\mathrm{m}^p$ | Multiply by the gyromagnetic ratio in Hz/T ($\gamma/(2\pi)$ for angular $\gamma$), then integrate in seconds. |
| Instantaneous frequency, $\mathrm{Hz}/\mathrm{m}^p$ | Integrate in seconds. |
| Accumulated phase, $\mathrm{rad}/\mathrm{m}^p$ | Divide the unwrapped phase by $2\pi$. |
| Accumulated phase, $\mathrm{cycles}/\mathrm{m}^p$ | Use the values directly or interpolate as needed. |

For $p=0$ the spatial unit drops out. Check channel order, basis normalization,
polarity and [coordinate frame](/theory/coordinate-systems) before combining
sources. The [forward exponent](/theory/encoding-model#signal-model) is positive.

## GIRF prediction

The GIRF models the gradient chain as a linear,
time-invariant system. Its calibrated frequency response predicts field
waveforms from prescribed physical gradients. [[7]](/references#ref-7)

[`GIRFModel`](/reference/girf-model) stores a centred transfer matrix and
frequency metadata. [`apply_girf`](/reference/apply-girf) applies that matrix
to three device-coordinate (DCS) gradient channels. For gradients in sequence
coordinates, check the [rotation and polarity](/reference/geometry#gradient-coordinate-conversion)
first. Extra dimensions, such as shots, are evaluated independently.

Match the response to the waveform dwell time and channel units, as in the
[identity-response example](/reference/girf-model#matched-grid-identity-example).
The model's frequency vector does not trigger resampling. Check the
[FFT boundary and response expansion limits](/reference/apply-girf#current-limits)
when choosing the waveform duration and response length.

### From the GIRF output to `kspha`

For a single shot, the default `apply_girf` layout is
`(nOut,nFieldSample)`. Use [`grad2traj`](/reference/utilities) with **`dim=2`**.
Its default `dim=1` would integrate across channels while preserving the array
shape. The trapezoidal integral starts at zero. Include any prephasing
gradient in the waveform, or add its accumulated moment at the first field
sample if the record starts later.

In this synthetic example the response is an identity on three first-order
channels in Hz/m. Device and grid axes and origins coincide. A prephaser
before the record contributes $-5$ cycles/m along $x$. The assertion checks
the moment at each ADC sample against the analytic result for a constant
gradient. The [`permutedims`](https://docs.julialang.org/en/v1.12/base/arrays/#Base.permutedims)
calls put time in rows for interpolation and terms in rows for encoding.

```julia
using HighOrderMRI
using Interpolations: LinearMonotonicInterpolation

dt = 10e-6                       # field dwell, s
nominal = zeros(3, 8)
nominal[1, :] .= 1e5             # Hz/m
Hw = zeros(ComplexF64, 8, 3, 3)
for a in 1:3
    Hw[:, a, a] .= 1
end
predicted = apply_girf(nominal, Hw)
k = grad2traj(predicted, dt; dim=2)
k[1, :] .+= -5.0                 # initial x moment, cycles/m

times = collect(0:5) .* 4e-6     # ADC times, s
start_time, τ = 20e-6, 2e-6
query = times .+ (start_time + τ)
@assert minimum(query) >= 0 && maximum(query) <= (size(k, 2) - 1) * dt
k_adc = InterpTrajTime(permutedims(k), dt, start_time + τ, times;
    intermode=LinearMonotonicInterpolation())
kspha = zeros(9, length(times))
kspha[2:4, :] .= permutedims(k_adc)
@assert kspha[2, :] ≈ -5.0 .+ 1e5 .* query
```

For a different calibration, map each output channel to its
[solid-harmonic row](/theory/encoding-model#solid-harmonic-basis-order).
The three rows in the example contain the **total** first-order trajectory.
If a calibration reports only the deviation from nominal, add the nominal
trajectory in the same frame and at the same sample times.

## Interpolation to ADC times

[`InterpTrajTime`](/reference/interp-traj-time) accepts coefficient samples in
rows and field terms in columns. For shot $i$, field sample $h$ is placed at

$$
t^{\mathrm{field}}_{h,i}=(h-1)\,dt-(\mathrm{StartTime}_i+\tau).
$$

For a sample acquired at $t_\mathrm{ADC}$, the interpolated coefficient is
$k_i(t_\mathrm{ADC}+\mathrm{StartTime}_i+\tau)$. A positive offset queries a
later point in the original waveform. `StartTime` is the chosen ADC time
origin minus the time of the first field sample. The residual delay $\tau$
uses the same units.

Use the [linear-signal example](/reference/interp-traj-time#check-the-sign-on-a-linear-signal)
to check the sign. Inspect the shifted ADC interval for every shot. Outside
the measured support, `InterpTrajTime` returns zero even if the last measured
moment was nonzero.

For multiple shots, `InterpTrajTime` takes coefficients in
`(nShot,nFieldSample,nTerm)` order, one offset per shot and ADC times in
`(nShot,nSam)` order. Given its output `k_adc`, use
`permutedims(k_adc, (3,2,1))` and `permutedims(adc_times)` for LowRank when
each shot encodes the same image. For Explicit, flatten these arrays to
`(nTerm,nSam*nShot)` and `(nSam*nShot,)`, with samples varying fastest.

### ADC timing in EPI

Preserve the acquisition time of **each sample** across the echo train.
For example, suppose a gradient-echo EPI acquisition has 128 samples per
line, 4 μs ADC dwell and 700 μs between the first samples of consecutive
lines. Relative to the first ADC sample, line 1 ends at 508 μs and line 2
starts at 700 μs. A contiguous dwell-time vector would put that second
start at 512 μs. Use the recorded timestamps or reconstruct them from the
sequence timing, including gaps. If you reverse alternate lines for storage,
apply the same permutation to samples, coefficients, times and weights.

The operator multiplies `times` directly by the static field map in Hz.
Use seconds relative to the phase reference of the unknown image. For
example, if the image includes the static phase at the central echo, subtract
that echo time from every ADC timestamp on the same clock. Earlier samples
then have negative times. Preserve the field query times by adding the same
offset to `StartTime`. Resetting `times` to zero on each line would discard
the off-resonance phase between lines.

When a delay is reported in **samples**, first identify the clock. An offset
of two ADC samples in this example is 8 μs. Two field samples at 10 μs dwell
would be 20 μs. With seconds as inputs, `FindDelay` returns seconds, so pass
`StartTime + τ` directly to `InterpTrajTime`. This offset shifts the field
lookup only. Keep `times` unchanged for the static map.

## Model-based delay estimation

[`FindDelay`](/reference/find-delay) and
[`FindDelay_multishot`](/reference/find-delay-multishot) follow the model-based
synchronization approach of Dubovan and Baron. [[8]](/references#ref-8)
The package uses density weights in each image reconstruction, then an
unweighted scalar delay update with JumpFact acceleration. At each iteration
both estimators call [`samplingDensity`](/reference/sampling-density#coordinate-and-weight-scaling)
on the interpolated $k_x,k_y$ in physical units. They omit the per-axis
voxel spacings used in the [reconstruction workflow](/guide/reconstruction#density-weighting).
A common spacing cancels in the helper's normalization. Unequal spacings
can give different relative weights. Keep the physical coefficients in
`kspha` because the same rows also encode the image.

For the current delay estimate $\tau$, reconstruct $x_\tau$ using $A_\tau$, and define

$$
r_\tau=y-A_\tau x_\tau,\qquad b_\tau=B_\tau x_\tau.
$$

When $b_\tau\ne 0$, the linearization
$r_\tau\approx\Delta\tau\,b_\tau$ gives the implemented update

$$
\Delta\tau=J\,\operatorname{Re}\!\left(
\frac{b_\tau^H r_\tau}{b_\tau^H b_\tau}\right).
$$

Here $J$ is the current JumpFact. The estimator uses a five-tap filter to
differentiate the field coefficients in time. It then interpolates these
derivatives using the same delay to form $B_\tau$. For a coefficient
sequence $k$ sampled with interval $dt$, the filtered derivative at field
sample $h$ is

$$
\dot k_h\approx\frac{k_{h+2}+2k_{h+1}-2k_{h-1}-k_{h-2}}{8\,dt},
$$

with zeros beyond the record. The static term $t_{ji}\Delta f_{0,v}$ stays
fixed because only the field lookup shifts. For the positive phase convention,

$$
\frac{\partial}{\partial\tau}e^{\mathrm{i}2\pi\Phi_\tau}
=e^{\mathrm{i}2\pi\Phi_\tau}\,
\mathrm{i}2\pi\frac{\partial\Phi_\tau}{\partial\tau}.
$$

After updating $\tau$, the estimator replaces $J$ by $\max(1,J/2)$
when the update changes sign. It tests the magnitude of the update and returns
$\tau-\Delta\tau(J-1)/J$ with the final $J$.

::: warning Order selection in the delay derivative
Both estimators compute `kspha_dt` from **all input columns**. The explicit
operator applies `recon_terms` to the phase coefficients only. With
`recon_terms="110"`, for example, a nonzero second-order field still enters
the derivative although it is absent from the forward phase. To estimate
delay without it, zero columns 5–9 in a copy of the nine-column record
before calling the estimator. For a nominal trajectory, supply its
integrated coefficients directly in columns 2–4.
:::

To check the derivative with a fixed image $x$, compare $B_\tau x$ with
$(A_{\tau+h}x-A_{\tau-h}x)/(2h)$ over several small $h$. Keep the shifted
queries inside the measured interval. The filtered derivative is an
approximation and can differ from the derivative of the interpolant,
particularly near record boundaries.

The [single-shot CPU example](/reference/find-delay#prepare-a-cpu-call)
uses `arrayType=Array`, a solver type such as `CGNR` and a regularization
object. There are no `use_gpu` or `λ` keywords. Supply `Δτ_min` explicitly
in the input floating-point type. With times in seconds, the default
`0.005` means **5 ms**. The log labels `τ/dt` and `Δτ/dt` as microseconds,
but these ratios count field samples.

::: warning Current limits of the delay estimators
The delay search starts at zero and has no iteration limit. `iter_max`
limits each image reconstruction. The returned delay carries no convergence
flag. Check that the data are sensitive to a timing shift, that the field
record covers the shifted readout, and that the result agrees with an
independent timing reference.

For [multishot estimation](/reference/find-delay-multishot), use Float64
inputs and supply the ADC times explicitly. The convenience overload gives
the time array the wrong shape. The residual calculation also reuses the
first shot's time vector for every shot. If shot timings differ, this can
give an incorrect static off-resonance phase.
:::

The multishot method estimates a single delay while preserving the supplied
start offset for each shot. If you use [coil compression](/guide/coil-compression),
apply the same transform to the data and the coil maps.

Other trajectory-correction methods, including spiral delay calibration,
RING and trajectory auto-correction, address related errors with different
models and are not interchangeable implementations of this estimator.
[[9]](/references#ref-9) [[10]](/references#ref-10) [[11]](/references#ref-11)

## Phase preparation checklist

1. Integrate instantaneous coefficients once. Convert accumulated radians
   to cycles.
2. Match spatial units, frame and coefficient order to the
   [solid-harmonic basis](/theory/encoding-model#solid-harmonic-basis-order).
3. Check for prior [zeroth-order demodulation](/guide/reconstruction-protocol#reconstruction-term-selection)
   and any [concomitant phase](/theory/encoding-model#optional-concomitant-phase)
   already included in the field model.
4. Check sample ordering and timing across the data, encoding and density
   weights. Apply the same coil ordering and whitening or compression
   transform to data and coil maps.

Record timing offsets, tolerances, units and model version with the
acquisition. Use an independent field or timing reference to assess
synchronization and GIRF accuracy on measured data.
