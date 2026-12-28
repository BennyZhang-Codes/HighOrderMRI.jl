# Coordinate systems and encoding phase

A field camera may report coefficients about scanner isocentre while the
image grid is centred on an oblique slice. The same voxel then has two sets
of coordinates. Whichever frame you use, the predicted phase at that voxel
must agree at every ADC sample.

## From image coordinates to device coordinates

| Frame | Origin and axes | HighOrderMRI representation |
| --- | --- | --- |
| RPS | Slice or volume centre, along read, phase and slice axes | `gen_RPS_grid(geo)` |
| PCS | Patient coordinates, with left, posterior and superior axes | `RPS2PCS(geo, rps)` |
| DCS | Device coordinates defined by the scanner convention | `RPS2DCS(geo, rps)` |

Use metres throughout. A centred [`Grid`](/reference/grid-basis) has the
same voxel centres as `gen_RPS_grid(geo)` when dimensions, axis order and
voxel spacings agree. The grid stores no scanner metadata. Keep the image,
mask, static field map and complex coil maps in the same voxel order.

For a column vector $\mathbf u$ in RPS, the DCS position is

$$
\mathbf r=R\mathbf u+\mathbf d.
$$

Use `geo.R_RPS_DCS` for $R$ and `geo.T_DCS` for the image centre $\mathbf d$.
If the field calibration uses a different origin, subtract its DCS position
from $\mathbf d$ before evaluating the field. Verify axis polarity, patient
position and the calibration origin against acquisition metadata. See
[vendor conventions and their limits](/reference/geometry#coordinate-and-unit-conventions).

## Transforming the coefficients

At one sample, let $k_{0,D}$ and $\mathbf k_D$ be the uniform and linear
coefficients in the device frame. Substitution gives

$$
k_{0,D}+\mathbf k_D^T(R\mathbf u+\mathbf d)
=\underbrace{k_{0,D}+\mathbf k_D^T\mathbf d}_{k_{0,L}}
+\underbrace{(R^T\mathbf k_D)^T}_{\mathbf k_L^T}\mathbf u .
$$

Use $\mathbf k_L$ in rows 2–4 of `kspha`. The translation contributes
$\mathbf k_D^T\mathbf d$ cycles to row 1 **at each sample**. Check whether
the receiver or a previous demodulation has already removed that phase.
[Gradient rotation](/reference/geometry#gradient-coordinate-conversion)
maps three waveform channels and has no row for this offset.

Translating the origin can introduce lower-order terms. For a symmetric matrix
$Q$ representing a quadratic phase in cycles/m²,

$$
\mathbf r^TQ\mathbf r
=\mathbf u^T(R^TQR)\mathbf u
+2(R^TQ\mathbf d)^T\mathbf u+\mathbf d^TQ\mathbf d .
$$

For example, an $xz$ coefficient $b$ uses $Q_{13}=Q_{31}=b/2$.
The five quadratic [solid harmonics](/theory/encoding-model#solid-harmonic-basis-order)
span the trace-free symmetric matrices. For a general $Q$, separate the
isotropic component $\operatorname{tr}(Q)I/3$ first. In local coordinates,
its quadratic part is proportional to $x^2+y^2+z^2$, which can be supplied
using equal coefficients in the first two concomitant rows. Include the
induced linear and uniform terms from the **full** $Q$. For a cubic field, substitute
$R\mathbf u+\mathbf d$ into the full polynomial before collecting terms.

The four [concomitant terms](/theory/encoding-model#optional-concomitant-phase)
alone cannot represent every rotated quadratic. For example, tilting the
device $z$ axis towards $x$ turns $z^2$ into a combination of $z^2$, $xz$
and $x^2$. The $x^2+y^2$ channel would also introduce a $y^2$ term.
Express the result in the combined basis, including any induced lower-order
terms, and compare the total phase in both frames at the voxel centres.
If a physical contribution was redistributed across `kspha` and
`concomitant`, remove it from both arrays when testing its effect.
Setting `concomitant=nothing` alone leaves the terms folded into `kspha`.

## Choosing the encoding grid

- **Explicit** evaluates the supplied `grid.x`, `grid.y` and `grid.z`.
  To keep device-frame coefficients, use the three flattened coordinate
  components of `RPS2DCS(geo, gen_RPS_grid(geo))` as those vectors, with the
  original image dimensions and voxel spacings.
- **LowRank** builds its Fourier nodes from the first-order coefficients and
  voxel spacings. Use a centred Cartesian grid on the active axes and
  transform coefficients to that frame. Changing the coordinate vectors
  alone changes only the residual basis. See [NFFT sign and centring](/theory/encoding-model#nfft-sign-and-centring).

For an axis-aligned 2D slice displaced only along $z$, one option is to keep
centred $x,y$ and use the `Grid` keyword constructor with all dimensions,
spacings, `x`, `y` and `z=fill(z_s, nX*nY)`. Both operators then
evaluate $k_z z_s$ and the other $z$-dependent terms. If the coefficients
already refer to the slice centre, use local $z=0$ to avoid applying the
shift twice. A constant $z_s$ cannot represent a tilted plane in DCS.

## Check an oblique slice

This synthetic example compares the phase in cycles at every voxel for
two samples on a trajectory. The local grid has one plane at
$z=0$. The device coordinates include the tilt and the slice offset.

```julia
using HighOrderMRI

orientation = [0.8 0.0 -0.6; 0.0 1.0 0.0; 0.6 0.0 0.8]
geo = Geometry("SIEMENS", 2, [0.012, 0.015, 0.004], [6, 5, 1],
    "HFS", [0.010, -0.020, 0.015], orientation, 1)
grid = Grid(geo.MatrixSize..., (geo.FOV ./ geo.MatrixSize)...)
xyz = reshape(RPS2DCS(geo, gen_RPS_grid(geo)), :, 3)

k_device = [12.0 -16.0; -8.0 14.0; 22.0 5.0]  # cycles/m
k0_device = [0.025, -0.040]                     # cycles
kspha = zeros(9, 2)
kspha[2:4, :] .= transpose(geo.R_RPS_DCS) * k_device
kspha[1, :] .= k0_device .+ transpose(k_device) * geo.T_DCS

basis = basisfunc_spha(grid.x, grid.y, grid.z, collect(1:9))
phase_device = xyz * k_device .+ transpose(k0_device)
@assert basis * kspha ≈ phase_device
```

The comparison checks the algebra for the supplied geometry. On scanner
data, use an independently known off-centre landmark to check the physical
axis directions and origin.
