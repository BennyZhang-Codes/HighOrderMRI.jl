# First reconstruction on the CPU {#getting-started}

Start with a bright square on an 8 × 8 grid. Generate the 64 complex
samples a single receive coil would record, then reconstruct the square
from those samples with **Explicit** and **LowRank**. Everything runs on
the CPU without a data download.

New to MRI? A receiver records **k-space** samples. Each sample combines
signals from many image locations. The [encoding model](/concepts-overview)
describes how the scanner fields and the receive coil determine that mixture.

## Requirements

Use Julia 1.12 and Git. The repository includes `MRIGeometry`.
Run these commands in a terminal to install the package from `main`.

```bash
git clone https://github.com/BennyZhang-Codes/HighOrderMRI.jl.git
cd HighOrderMRI.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

To use a release, run `git checkout vX.Y.Z` between `cd` and the command
that calls `Pkg.instantiate()`. Replace `vX.Y.Z` with the release tag.

Start Julia in the project directory.

```bash
julia --project=.
```

Run the Julia examples below in order in the same session.

## 1. Simulate a readout {#first-cpu-operator}

`HighOrderExplicitOp(...; implementation=:array)` evaluates the full
encoding phase. The forward operator maps the image to k-space. Its
adjoint maps k-space samples back to the image grid.

Here the readout covers the entire Cartesian grid. Three inputs describe
how each voxel contributes to each sample.

- `csm` is the coil sensitivity map. Setting it to one gives every
  voxel the same receive sensitivity. The mask includes all 64 voxels.
- `fieldmap` is the static frequency offset in Hz. Multiply by the elapsed
  time in seconds to get phase in cycles.
- `kspha` contains **integrated** dynamic field coefficients. Rows 2–4
  give the trajectory in cycles per metre. Row 5 adds a small quadratic
  phase term proportional to $xy$.

```julia
using HighOrderMRI

T = Float32
nX, nY, nZ = 8, 8, 1
nSam = nX * nY

grid = Grid(nX, nY, nZ, T(1e-3), T(1.2e-3), T(5e-3))
times = collect(range(zero(T), T(2e-3); length=nSam))

# Rows: zeroth order, x, y, z, and five second-order terms.
kspha = zeros(T, 9, nSam)
kx = T.(-4:3) ./ (T(nX) * grid.Δx)
ky = T.(-4:3) ./ (T(nY) * grid.Δy)
kspha[1, :] .= T(0.05)                            # cycles
kspha[2, :] .= repeat(kx, nY)                     # cycles/m
kspha[3, :] .= repeat(ky; inner=nX)               # cycles/m
kspha[5, :] .= range(T(-500), T(500); length=nSam) # cycles/m²

fieldmap = reshape(
    collect(range(T(-15), T(15); length=nX * nY)), nX, nY)
csm = ones(Complex{T}, nX, nY, 1)
mask = trues(nX, nY)

op = HighOrderExplicitOp(grid, kspha, times;
    fieldmap, csm, mask, arrayType=Array, nBlock=4)

image = zeros(Complex{T}, nX, nY)
image[3:6, 3:6] .= one(T)
signal = reshape(op * vec(image), nSam, 1)
backprojection = reshape(adjoint(op) * vec(signal), nX, nY)
```

`signal` has shape `(nSam,nCha)`. The adjoint gives the backprojection
$A^H y$. The next step solves for the image. See the [encoding model](/theory/encoding-model)
for the positive phase convention, the factor `1/sqrt(count(mask))`
and the order of the field coefficients.

::: details How to arrange several readouts

LowRank uses `kspha` of size `(nTerm, nSam, nDyn)`, `times` of size
`(nSam, nDyn)` and data of size `(nSam, nDyn, nCha)`. All `nDyn`
readouts describe the same image. For `recon_HOOp` combine the first two
axes with `reshape(data, nSam * nDyn, nCha)`, keeping the sample order.

:::

## 2. Recover the image {#first-reconstruction}

`recon_HOOp` applies the sample weights to both the data and the
operator. Conjugate gradients on the normal equations (CGNR) iteratively
fit the predicted samples to the measured ones.
The L2 penalty discourages large image values. Even with noise-free data,
a regularized reconstruction can differ slightly from the original image.

```julia
using RegularizedLeastSquares

weight = ones(Complex{T}, nSam)
rec_params = Dict{Symbol,Any}(
    :solver => CGNR,
    :reg => L2Regularization(T(1e-4)),
    :iterations => 20,
    :reconSize => (nX, nY),
)
reconstructed = recon_HOOp(op, signal, weight, rec_params)
```

The result is a CPU array of size `(nX,nY)`. Supply one complex weight
per sample. The wrapper repeats the weights across coils and uses
`abs2.(weight)` in the normal operator. Unit weights suffice here.
For non-Cartesian data, see [density weighting](/guide/reconstruction)
and the [`recon_HOOp` reference](/reference/recon-hoop).

## 3. Compare LowRank with Explicit {#use-the-lowrank-representation}

For this 2D example, LowRank evaluates the in-plane Fourier terms
with a nonuniform FFT (NFFT) and approximates the modulation due to off-resonance
and higher-order fields. The default method, Incremental Shared,
builds a shared spatial basis one readout at a time.

Use the original `signal` for reconstruction so both methods fit the same data.

```julia
op_lr = HighOrderLowRankOp(grid, kspha, times;
    fieldmap, csm, mask,
    arrayType=Array,
    L_rank=4,
    rsvd_oversample=4,
    rsvd_seed=1234,
    shared_basis_tol=T(1e-3),
)
signal_lr, reconstructed_lr = try
    samples = reshape(op_lr * vec(image), nSam, 1)
    result = recon_HOOp(op_lr, signal, weight, rec_params)
    samples, result
finally
    close(op_lr)
end

@assert size(signal_lr) == size(signal) == (64, 1)
@assert size(reconstructed_lr) == size(reconstructed) == (8, 8)
@assert all(isfinite, reconstructed_lr)
errors = (
    forward = raw_complex_nrmse(signal_lr, signal),
    explicit_image = raw_complex_nrmse(reconstructed, image),
    lowrank_image = raw_complex_nrmse(reconstructed_lr, image),
)
@show errors
display(round.(abs.(reconstructed_lr); digits=2))
```

Look for a bright 4 × 4 square in rows and columns 3–6. The display rounds
only the magnitudes. The [relative errors](/reference/image-metrics#raw_complex_nrmse)
use the original complex arrays, with no phase or intensity adjustment.

- `forward` compares the two predicted signals for the **same input image**.
  It includes both Fourier interpolation and phase approximation.
- `explicit_image` and `lowrank_image` compare each reconstruction with the
  **known square**. They also reflect the regularization and solver iterations.

For reference, a CPU run with Julia 1.12.7 and the settings above gave
relative errors of about `4.44e-4`, `1.01e-4` and `5.36e-4`, respectively.
These are dimensionless ratios for this synthetic image. The last digits
can vary with the numerical libraries.

This example has one readout. To see how the spatial basis is shared
across readouts, follow the [Incremental Shared diagram](/theory/low-rank#method-overview).

For the local randomized SVD, `L_rank + rsvd_oversample` must fit
within `min(nSam,count(mask))`. The tolerance `shared_basis_tol` controls
how closely the shared basis represents the retained local factors.
Check image accuracy separately. See the [low-rank derivation](/theory/low-rank)
and the [LowRank API](/reference/highorderlowrankop).

## CUDA availability

The CPU example ends here. For GPU execution, check which NVIDIA devices CUDA.jl can use.

```julia
using CUDA

CUDA.functional()
CUDA.devices()
```

Set `arrayType=CuArray` and match the precision of the data and coil maps
to the physical inputs. CUDA LowRank and GPU-resident Explicit operators
usually take the data and weights on the primary GPU. Some LowRank paths
also [accept CPU inputs](/reference/recon-hoop#solver-and-storage-choices).
`recon_HOOp` returns the reconstructed image on the CPU.

Device IDs in `gpus` start at zero and refer to the GPUs visible to Julia.
For example, `gpus=[0,1]` selects the first two. `rsvd_distribution` controls
local randomized SVD during basis construction. `normal_distribution`
controls how the solver distributes work across coils, readouts or shared
modes. The default, `:auto`, uses one device unless you select the
[multi-GPU pruned FFT path](/guide/multi-gpu#pruned-fft-on-rank-workers)
with `normal_method=:standard`.

For multi-GPU execution, start Julia with multiple threads.

```bash
julia --threads=auto --project=.
```

LowRank uses a centred Cartesian grid on active NFFT axes. Editing coordinate vectors alone does not update the Fourier encoding. See [coordinate scope](/theory/encoding-model#coordinate-scope) before applying a permutation, reversal, or physical offset.

## Reading paths

- [Reconstruction overview](/concepts-overview) introduces the inputs and shows how fields affect the signal.
- [Choose an operator](/guide/operators) compares the two families and their defaults.
- [Reconstruction workflow](/guide/reconstruction) explains sample weights and how to check a result.
- [API reference](/api) lists arguments, array dimensions and return values.

## Build the documentation locally

::: details Instructions for documentation contributors

The website source lives in this package's `docs/` directory on `main` and
`dev_jinyuan`. It uses VitePress with Node.js 22 and Julia compatible with the
selected code commits. Publication, page validation and preview tools use an
independent Julia environment in `docs/publish`; PyCall/PyPlot remain the
existing plotting backend for package examples.

Pushes to `main` publish `dev/`. Pushes to `dev_jinyuan` do not run the
documentation workflow; code CI remains separate.
A published, non-prerelease `vX.Y.Z` release adds its version directory and
advances `stable/` to the newest formal release. The root URL opens stable.
Pull requests to `main` build labelled candidates without publishing. Published navigation
contains `dev/`, `stable/` and formal versions.

The workflow resolves exact code and documentation commits at build time.
Branch pages use the `docs/` stored with their code commit; new release pages
use the tagged commit's own `docs/`. Existing archived release identities,
including the original separately frozen `v0.1.0` documentation, remain fixed.
The complete versioned build still checks API coverage, CPU examples, links,
math and figures before publishing any pages.

`gh-pages` stores only generated output and provenance. After all versions
pass, the workflow updates that archive and deploys the same archive commit.
Archive updates retain history, protect published release identities and skip
superseded branch builds. No dedicated documentation source branch or SHA
synchronization commit is required. Handwritten guides and theory are edited
in `docs/src/`; API fragments are generated from code docstrings.

For an existing formal release, run the Documentation workflow from `main`
with `release_tag` set to that existing published tag. This
rebuilds its frozen inputs without moving the tag. See `docs/RELEASING.md`
for the release and local-build contract.

The legacy `code-version.json` and `versions.json` retain the original frozen
snapshots for explicit local builds. CI uses its resolved publication plan,
recorded in the generated `publication-plan.json` and `versions.json`.
For a local fixed-snapshot preview, prepare exact clean code checkouts under
`DOCS_CODE_ROOT`, one directory per full code SHA, then run:

```bash
julia --startup-file=no --project=docs/publish -e 'using Pkg; Pkg.instantiate()'
npm ci --prefix docs
export DOCS_CODE_ROOT=/absolute/path/to/prepared-code-checkouts
export DOCS_CHECK_EXAMPLES=1
npm run docs:build-site --prefix docs -- --preview
npm run docs:preview --prefix docs
```

To edit interactively, supply the selected exact code checkout as
`DOCS_CODE_PATH`, run `npm run docs:generate-api --prefix docs -- --preview`,
then `npm run docs:dev --prefix docs`. The generated API fragments and website
output are disposable build products.

:::
