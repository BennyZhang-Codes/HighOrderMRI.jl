using CUDA
using LinearAlgebra
using NFFT

export HighOrderLowRankOp, @rebuild_HOOp

include("LowRank/gpu_buffers.jl")
include("LowRank/phase_model.jl")
include("LowRank/Basis/rsvd_kernels.jl")
include("LowRank/Basis/rsvd.jl")
include("LowRank/Basis/distributed_rsvd.jl")

include("LowRank/Factors/distributed_factor_gather.jl")
include("LowRank/Factors/packed_spatial_basis.jl")
include("LowRank/Factors/projection_budget.jl")
include("LowRank/Factors/projection_workspace.jl")
include("LowRank/Factors/projection_pipeline.jl")
include("LowRank/Factors/factor_projection.jl")
include("LowRank/Factors/regenerated_spatial_basis.jl")
include("LowRank/Factors/per_readout_cache.jl")

include("LowRank/Basis/coefficient_fit.jl")
include("LowRank/Basis/phase_error.jl")
include("LowRank/Basis/per_readout.jl")
include("LowRank/Basis/incremental_shared.jl")
include("LowRank/Basis/incremental_distributed.jl")
include("LowRank/Basis/incremental_sampling.jl")
include("LowRank/Basis/joint_spatial_basis.jl")
include("LowRank/Basis/joint_adaptive_spatial_basis.jl")
include("LowRank/Basis/dual_region_sampling.jl")
include("LowRank/Basis/dual_region_fit.jl")
include("LowRank/Basis/dual_region_builder.jl")
include("LowRank/Basis/weighted_cur_sampling.jl")
include("LowRank/Basis/weighted_cur_fit.jl")
include("LowRank/Basis/weighted_cur_builder.jl")

"""
    @rebuild_HOOp variable constructor_expression

Safely replace a large high-order operator stored in `variable`.

If `variable` is already defined, its current value is closed when it supports
`Base.close`, and the caller's binding is then set to `nothing`. A full Julia
GC runs only after all temporary references to the old value have left scope.
Finally, `constructor_expression` is evaluated and assigned to `variable`.

The constructor expression is evaluated after the old binding is cleared.
Other references may still keep the old operator or its arrays alive. If the
new construction fails, the previous binding is not restored.

# Example

```julia
@rebuild_HOOp HOOp HighOrderLowRankOp(
    grid,
    kspha,
    times;
    arrayType=CuArray,
    gpus=[1, 2, 3],
)
```

The first argument must be a plain variable name. In a local scope, its type
must permit assignment of `nothing`.
"""
macro rebuild_HOOp(variable, constructor_expression)
    variable isa Symbol || throw(ArgumentError(
        "@rebuild_HOOp expects a variable name as its first argument",
    ))

    return esc(quote
        if @isdefined $variable
            let old_operator = $variable
                if old_operator !== nothing &&
                   Base.applicable(Base.close, old_operator)
                    Base.close(old_operator)
                end
            end
            $variable = nothing
        end

        # No temporary or caller binding now retains the old operator. Return
        # its arrays to CUDA.jl's pool before evaluating the new constructor.
        Base.GC.gc(true)
        $variable = $constructor_expression
    end)
end

mutable struct HighOrderLowRankWorkspace{AV}
    grid_flat_prod   :: AV
    grid_flat_ctprod :: AV
    k_signal         :: AV
    k_weighted       :: AV
    x_weighted       :: AV
    x_masked         :: AV
    x_l              :: AV
end

"""
Configuration and owned state for a low-rank reconstruction backend.

By default the first `normalOperator` request initializes the workers. Rank distribution
and `channel_storage=:local` also initialize on a forward or adjoint request.
Fixed-rank Packed24 W-CUR can prepare scheduled rank workers during construction.

The parent `HighOrderLowRankOp` owns `operator` and its persistent GPU workers.
Shared and streamed per-readout adjoints can reuse channel/readout workers
after initialization. `release_highorder_normal_backend!(op)` releases the
owned backend and clears its cached weights; `close(op)` also closes a parent
per-readout cache when present. Closing a derived normal view does not release
these shared resources.
"""
mutable struct HighOrderNormalBackend
    distribution :: Symbol
    gpus          :: Vector{Int}
    verbose       :: Bool
    operator      :: Union{Nothing,AbstractLinearOperator}
    weights2      :: Union{Nothing,AbstractVector}
    sample_batch_size :: Int
    primary_gpu   :: Int
    method        :: Symbol
    coil_batch_size :: Int
    options       :: NamedTuple
end

HighOrderNormalBackend(distribution, gpus, verbose, operator, weights2, sample_batch_size, primary_gpu, method, coil_batch_size) =
    HighOrderNormalBackend(distribution, gpus, verbose, operator, weights2,
        sample_batch_size, primary_gpu, method, coil_batch_size, (;))
HighOrderNormalBackend(distribution, gpus, verbose, operator, weights2, sample_batch_size, primary_gpu) =
    HighOrderNormalBackend(distribution, gpus, verbose, operator, weights2,
        sample_batch_size, primary_gpu, :standard, 8)
HighOrderNormalBackend(distribution, gpus, verbose, operator, weights2, sample_batch_size) =
    HighOrderNormalBackend(distribution, gpus, verbose, operator, weights2, sample_batch_size,
        isempty(gpus) ? 0 : first(gpus))

HighOrderNormalBackend(distribution, gpus, verbose, operator, weights2) =
    HighOrderNormalBackend(distribution, gpus, verbose, operator, weights2, 12_000_000)

"""
    HighOrderLowRankOp

Represent high-order MRI encoding with NFFT Fourier transforms and low-rank
residual-phase factors. Its element type is `Complex{T}`, with real precision
`T` as the first type parameter.

The zeroth-order coefficient supplies a temporal phase. In 3D, NFFT handles
`kx*x + ky*y + kz*z`; in 2D it handles only `kx*x + ky*y`, leaving `kz*z` in
the residual. Static off-resonance, selected higher-order terms, and optional
concomitant terms also enter the residual. The forward phase uses
`exp(+2π * im * phase)` and normalization `1/sqrt(nVox)`, where `nVox` is
the number of masked voxels.

Incremental Shared (`method=:incremental_shared`, the default) builds local
factors for each readout and merges their spatial directions.
`method=:per_readout` retains independent factors from the same rSVD front end.
Local truncation, incremental sharing, and optional final recompression introduce distinct approximation
errors. Incremental sharing is not a global optimal SVD of all readouts.

Construct the operator with either the single-readout or multi-readout
constructor below. The object owns mutable workspaces and optional GPU
workers; it and its derived normal views must not be used concurrently.
Use `close(op)` to release owned distributed resources and streaming caches.
See [Low-rank theory](@ref LowRankTheory) for the factorization and
[Resource ownership](@ref Resources) for reuse and cleanup.

Direct Shared (`method=:direct_shared`) uses `strategy=:per_readout` for
snapshot-prefix selection with per-readout checks, or `strategy=:global`
for all-time coefficient recompression and global H-error selection.
"""
mutable struct HighOrderLowRankOp{
    T, F1, F2, 
    P  <: AbstractNFFTPlan{T},
    AQ <: AbstractArray{Complex{T}, 2},
    AB <: AbstractArray{Complex{T}, 2},
    AC <: AbstractArray{Complex{T}, 2},
    W  <: HighOrderLowRankWorkspace,
    S  <: AbstractVector{Complex{T}}
    } <: HOOp{Complex{T}}
    nSam       :: Int
    nVox       :: Int
    nCha       :: Int
    nDyn       :: Int
    L          :: Int                    # SVD truncation rank
    
    basis_layout :: Symbol               # :shared or :per_readout
    per_readout_storage :: Symbol        # :gpu, :cpu, or :regenerate
    per_readout_cache_size :: Int
    readout_cache :: Union{Nothing,PerReadoutCache{T,P}}
    q          :: AQ                     # temporal factors; rows grouped by readout
    basis      :: AB                     # shared columns or consecutive per-readout VΣ blocks
    csm        :: AC                     # [nVox, nCha]
    
    nfftplan   :: Union{Nothing,P}       # rank-distributed plans live on the workers
    readout_plans :: Vector{P}           # per-readout plans; empty for :shared
    nfft_traj  :: Array{T,3}             # signed normalized NFFT nodes [nDim, nSam, nDyn]
    mask_idx   :: AbstractVector{Int32}  # Extracted 3D mask indices
    grid_size  :: Tuple                  # gridding size

    workspace  :: W
    normal_backend :: HighOrderNormalBackend

    nrow       :: Int
    ncol       :: Int
    symmetric  :: Bool
    hermitian  :: Bool
    prod!      :: Function
    tprod!     :: F1
    ctprod!    :: F2
    nprod      :: Int
    ntprod     :: Int
    nctprod    :: Int
    Mv         :: S                  # Dynamically adapted CPU/GPU Vector
    Mtu        :: S                  # Dynamically adapted CPU/GPU Vector
end
LinearOperators.storage_type(op::HighOrderLowRankOp) = typeof(op.Mv)


include("LowRank/operator_options.jl")
include("LowRank/Basis/global_basis.jl")
include("LowRank/operator_setup.jl")
include("LowRank/Execution/streaming_nfft_plan.jl")
include("LowRank/Execution/operator_products.jl")
include("LowRank/Execution/batched_normal_operator.jl")
include("LowRank/Execution/multi_gpu_normal_operator.jl")
include("LowRank/Execution/normal_operator.jl")
include("LowRank/Execution/rank_shared_schedule.jl")
include("LowRank/Execution/rank_shared_pipeline.jl")
include("LowRank/Execution/rank_batch_pipeline.jl")
include("LowRank/Execution/rank_sharded_shared.jl")
include("LowRank/Execution/channel_sharded_shared.jl")


"""
    HighOrderLowRankOp(
        grid :: Grid{T} ,
        kspha :: AbstractArray{T, 2} ,
        times :: AbstractArray{T, 1} ;
        kwargs...
    ) where T <: AbstractFloat

Construct the operator for one readout by adding a singleton readout dimension
and forwarding to the multi-readout constructor.

`kspha` has shape `(nTerm, nSam)` with 9 or 16 solid-harmonic coefficients,
and `times` has shape `(nSam,)`. Their real element type matches `Grid{T}`.
Use seconds for `times` when `fieldmap` is in Hz. Keyword options, coordinate
conventions, and resource ownership are those of the multi-readout constructor.

The default nominal trajectory is obtained after reshaping `kspha`. An
explicit `k_nominal` keyword must still have shape `(3, nSam, 1)`, because
keyword arguments are forwarded unchanged. `concomitant` accepts either
`(4, nSam)` or `(4, nSam, 1)` for this overload.

The result has dimensions `(nSam*nCha, prod(grid.matrixSize))` and element
type `Complex{T}`. The image vector covers the full grid; the forward ignores
masked-out voxels and the adjoint fills those voxels with zero.
"""
function HighOrderLowRankOp(
    grid        :: Grid{T}                                                             ,
    kspha       :: AbstractArray{T, 2}                                                 , 
    times       :: AbstractArray{T, 1}                                                 ;
    kwargs...          
    ) where T <: AbstractFloat
    kspha = reshape(kspha, size(kspha, 1), size(kspha, 2), 1)
    times = reshape(times, :, 1)
    return HighOrderLowRankOp(grid, kspha, times; kwargs...)
end

"""
    HighOrderLowRankOp(
    grid              :: Grid{T}                                                             ,
    kspha             :: AbstractArray{T, 3}                                                 ,
    times             :: AbstractArray{T, 2}                                                 ;
    method            :: Symbol                    = :incremental_shared                     ,
    strategy          :: Union{Nothing,Symbol}     = nothing                                 ,
    policy            :: Union{Nothing,Symbol}     = nothing                                 ,
    fieldmap          :: AbstractArray{T}          = zeros(T, grid.matrixSize...)            ,
    csm               :: AbstractArray{Complex{T}} = ones(Complex{T}, grid.matrixSize..., 1) ,
    mask              :: AbstractArray{Bool}       = trues(grid.matrixSize...)               ,
    concomitant                                    = nothing                                 ,
    recon_terms       :: Union{Nothing,AbstractString} = nothing                            ,
    k_nominal         :: AbstractArray{T, 3}       = kspha[2:4, :, :]                        ,

    arrayType         :: Type{<:AbstractArray}     = Array                                   ,
    gpus              :: Vector{Int}               = [0]                                     ,
    L_rank            :: Int                       = 15                                      ,
    rsvd_seed         :: Int                       = 1234                                    ,
    rsvd_chunk        :: Int                       = 4096                                    ,
    rsvd_oversample   :: Int                       = 5                                       ,
    rsvd_finalize     :: Symbol                    = :svd                                    ,
    rsvd_backend      :: Symbol                    = :auto                                   ,
    rsvd_distribution :: Symbol                    = :auto                                   ,
    per_readout_storage:: Symbol                   = :gpu                                    ,
    per_readout_cache_size:: Int                   = 5                                       ,
    per_readout_gather:: Symbol                    = :pipeline                               ,
    per_readout_host_cache_bytes:: Int             = 0                                       ,
    shared_rank_max   :: Union{Nothing,Int}        = nothing                                 ,
    shared_basis_tol  :: T                         = T(1e-2)                                 ,
    shared_noadd_check::Bool                       = false                                   ,
    global_basis_tol  :: Union{Nothing,T}          = nothing                                 ,
    global_basis_rank :: Union{Nothing,Int}         = nothing                                 ,
    global_basis_weights                            = nothing                                 ,
    global_basis_coil_weighting :: Bool              = false                                   ,
    shared_readout_count :: Union{Nothing,Int}       = nothing                                 ,
    shared_fit_samples :: Union{Nothing,Int}         = nothing                                 ,
    shared_basis_report :: Union{Nothing,Ref}        = nothing                                 ,
    epsilon_H         :: Union{Nothing,Real}        = nothing                                 ,
    adaptive_options  :: NamedTuple                = (;)                                     ,
    joint_snapshots   :: Int                       = 256                                     ,
    joint_samples     :: Int                       = 512                                     ,
    joint_roi_tol     :: Union{Nothing,T}          = nothing                                 ,
    joint_basis_report:: Union{Nothing,Ref}        = nothing                                 ,
    normal_distribution:: Symbol                   = :auto                                   ,
    normal_method     :: Symbol                    = :standard                               ,
    normal_coil_batch_size :: Int                  = 8                                       ,
    normal_options    :: NamedTuple                = (;)                                     ,
    normal_sample_batch_size:: Int                 = 12_000_000                              ,
    nfft_center_correction :: Bool                 = true                                    ,
    verbose           :: Bool                      = false                                   ,
    ) where T <: AbstractFloat

Select `method=:per_readout`, `:incremental_shared` (default), or
`:direct_shared`. Direct Shared uses `strategy=:per_readout` by default or
`:global` with an explicit `epsilon_H`. Construction and execution options
are independent.

Construct a low-rank encoding operator for `nDyn` readouts. The defaults use
CPU arrays, local rSVD, a shared spatial basis, and single-device execution.
The keyword `normal_distribution` selects reconstruction execution;
`rsvd_distribution` independently selects how the factors are built.

`method=:direct_shared, strategy=:global, epsilon_H=0.01` selects
Direct Shared Global. It builds a stable snapshot master, fits all actual
time rows, then uses blocked QR/small SVD and paired residual checks to select
the final shared rank. K, J and the parent cap start at 128, 512 and 32;
only a failed check triggers bounded expansion. For the default Global policy, `shared_rank_max` remains
the hard parent cap. `adaptive_options` forwards resource and evaluation
keywords to `joint_adaptive_spatial_basis`; `rsvd_seed` and `rsvd_chunk`
provide its seed and chunk size. No NFFT setting changes.

The target is the global relative Frobenius error of the pure residual H
over all readouts and masked voxels. It excludes k0, first-order NFFT,
center phase, CSM, weights and normalization. The checks are empirical:
`sqrt(mean(loss)+4SE)` is a heuristic, not a probability certificate or an
image-error guarantee. `joint_basis_report` receives construction, empirical,
external-audit and certification states without retaining factor arrays.
Budget failure fills that report and throws instead of constructing an
operator from partial factors. Existing `shared_basis_tol` and
`global_basis_tol` retain their old meanings; Direct Shared Global requires
`global_basis_tol=nothing` and does not impose `joint_roi_tol`.

With `policy=:dual_region`, `epsilon_H` is tested separately on the whole mask
and its high-|B0| region using independent samples of the deployed factors.
An omitted `shared_rank_max` leaves rank selection to the tolerance and the
resource budget. See the Global strategy guide for the expansion controls.

With `policy=:weighted_cur`, the residual phase basis uses a weighted CUR
intersection and a weighted least-squares fit from the rounded temporal
factor. Use `adaptive_options=(; fixed_rank=R)` for a fixed rank or leave it
unset for adaptive selection. `shared_rank_max` is a hard cap in both modes.
This policy requires Float32 physical inputs and supports dense ComplexF32
and Packed24 factors. The additional ROI mass in the weighted cross defaults
to `adaptive_options.roi_weight=0.25`. A value of zero retains population
sampling correction and the same independent mask and ROI checks. Both sampled
relative complex phase errors must meet `epsilon_H`. Read `joint_basis_report[]`
after a construction failure. See the Weighted CUR guide for report fields
and for the distinction between construction and solver memory.

The Per-readout strategy and its `joint_*` sampling controls remain available
with their existing per-readout validation semantics.

# Inputs and coordinate convention

- `grid`: reconstruction grid with shape `(nX,nY,nZ)`. NFFT assumes the
  centered regular coordinates implied by its dimensions and voxel spacings
  on the active Fourier axes. Arbitrarily transforming those coordinates
  is not accounted for by `nfft_center_correction`.
- `kspha`: `(nTerm,nSam,nDyn)` time-integrated solid-harmonic coefficients,
  with `nTerm=9` or `16`. Readout index `i` selects `kspha[:,:,i]`. The basis
  ordering and normalization must match `basisfunc_spha`.
- `times`: `(nSam,nDyn)` sample times. Use seconds with a field map in Hz;
  each coefficient times its spatial basis must likewise give phase in cycles.
- `fieldmap`: real off-resonance map of shape `(nX,nY,nZ)`; the default is
  zero. `csm` contains complex coil maps of shape `(nX,nY,nZ,nCha)` and
  defaults to one coil with unit sensitivity. `mask` is a Boolean grid mask,
  all true by default. For `nZ==1`, shapes `(nX,nY)` for `fieldmap`/`mask`
  and `(nX,nY,nCha)` for `csm` are accepted. Use consistent real precision
  `T` and complex precision `Complex{T}`.
- `concomitant=nothing`: optional `(4,nSam,nDyn)` integrated coefficients
  for `z²`, `x²+y²`, `xz`, and `yz`. `(4,nSam)` is also accepted when
  `nDyn==1`. With coordinates in metres, coefficients are in cycles/m² in
  the same frame and origin. These terms enter the residual independently
  of `recon_terms`; they are already integrated and are not multiplied by
  `times` again.
- `recon_terms=nothing`: resolve to `"111"` for 9 coefficients or `"1111"`
  for 16. The binary digits select zeroth-, first-, second-, and third-order
  terms. A zero removes the selected order except at first order, where it
  substitutes `k_nominal`. This substitution preserves nominal Fourier
  encoding rather than removing it. `k_nominal` has shape `(3,nSam,nDyn)`,
  ordered `kx,ky,kz`; its default is the supplied first-order coefficients.
  First-order coefficients use cycles per coordinate-length unit.

In 2D, NFFT uses only `kx,ky`; any `kz*z` phase stays in the low-rank
residual. In 3D all three linear terms enter NFFT. The nodes on each active
axis are `-k*Δ`, with that axis's voxel spacing `Δ`. Keep
`nfft_center_correction=true` to include the half-voxel phase on even-sized
axes; odd-sized axes need no such phase. Zeroth-order phase, this correction,
and `1/sqrt(nVox)` are folded into `q` once.

# Local rSVD and shared approximation

- `L_rank=15` is the local truncation rank for every readout, not the final
  shared rank. `rsvd_oversample=5` sets the extra sketch width. Require
  `L_rank>0`, `rsvd_oversample>=0`, and
  `L_rank+rsvd_oversample <= min(nSam,nVox)`, where `nVox=sum(mask)`.
- `rsvd_seed=1234`: readout `i` uses seed `rsvd_seed+i-1`. Repeatability
  requires the same backend and setup configuration; changing device count
  or numerical libraries is not a bitwise-reproducibility guarantee.
- `rsvd_backend=:auto` chooses `:chunked` for `Array` and `:kernel` for
  `CuArray`. Explicit `:kernel` requires CUDA. `rsvd_chunk=4096` must be
  positive and is capped at `nVox`; it controls voxel chunks for the chunked
  phase products. It is not a limit on all setup arrays or factor storage.
- `rsvd_finalize=:svd` takes an SVD of the projected adjoint matrix.
  `:gram` uses a small Gram eigendecomposition to recover the retained
  factors. Both absorb the singular values into the spatial factors;
  finite-precision Gram calculations can lose accuracy in weak directions.
- `rsvd_distribution=:single` builds on the selected CPU or primary GPU.
  Explicit `:voxel` requires `CuArray`, `rsvd_finalize=:gram`, and backend
  `:kernel` or `:chunked`. One GPU is accepted; multiple GPUs divide masked
  voxels. The current partitioning requires at least one voxel per selected
  setup GPU. `:auto` chooses voxel distribution only with CUDA, multiple
  GPUs, kernel products, and Gram finalization. Chunked voxel setup requires
  explicit `:voxel`.
- `method=:incremental_shared` incrementally merges the local spatial factors.
  `shared_rank_max=128` is a positive cap, clamped to
  `min(nVox,L_rank*nDyn)` for this path; exceeding it throws rather than
  silently relaxing the tolerance. `shared_basis_tol=T(1e-2)` controls the
  additional relative Frobenius residual of each local spatial factor
  `V_i*Σ_i` under the shared projection. It is not an error target for the
  original phase matrix or reconstructed image. Use a finite nonnegative
  tolerance below one. Earlier readout coefficients receive zero rows when
  the basis grows; they are not recomputed by a final global projection.
- `global_basis_tol=nothing` preserves the incrementally shared factors.
  A nonnegative value of type `T` applies a final spectral recompression of
  that representation, introducing an additional error. This requires
  shared layout. Use a tolerance below one: the implementation accepts
  larger values, but its discarded-energy diagnostic is unreliable at
  `global_basis_tol>=1` because it retains at least one direction.

Local truncation, shared projection, final recompression, and NFFT
approximation are separate sources of error. A fixed `L_rank` does not
certify a total phase-matrix or image error. See
[Low-rank theory](@ref LowRankTheory) for the factor definitions and references.

# Optional no-add check

`shared_noadd_check=false` by default. Enabling it requires shared,
voxel-distributed rSVD. Once a shared basis exists, the update keeps its two
projection passes and forms the same explicit residual. It accumulates the
residual energy in FP64 and applies a guard near the tolerance threshold.
When that check accepts the existing basis, it skips the residual Gram matrix
and eigendecomposition; otherwise it follows the usual update.

This option changes basis construction only. It does not select a CG
execution strategy, reduce `L_rank`, change the tolerance, or remove the
residual workspace. Its early-return diagnostic uses the full residual norm,
which can differ from the ordinary diagnostic after tiny residual eigenvalues
are discarded. That diagnostic difference is not fed back into the factors.
The FP64 reduction does not make the preceding projection arithmetic FP64.

# Independent factors and storage

`method=:per_readout` keeps each readout's local factors independently.
The shared-rank cap and shared tolerance do not control those factors;
`global_basis_tol` and `shared_noadd_check=true` are unsupported here.

- `per_readout_storage=:gpu` materializes the spatial bank on `arrayType`.
  Despite the name, it uses CPU arrays with `arrayType=Array`.
- `:cpu` requires `CuArray` execution and keeps the complete spatial bank in
  host RAM, transferring readout blocks into a bounded GPU cache.
- `:regenerate` also requires CUDA and voxel-distributed kernel/Gram setup.
  It retains the original rSVD `Q/Z` and model maps, then generates uncached
  spatial blocks as `(H_iᴴ*Q_i)*Z_i`. It avoids materializing the full spatial
  bank, but retains metadata and regeneration workspaces and adds arithmetic.
  Regenerated factors are not promised to be bitwise identical to materialized
  factors.
- `per_readout_cache_size=5` is the positive number of resident readout slots
  per GPU, capped by the number of readouts. The streaming cache uses one
  pinned host staging buffer and completion events to protect reuse. With
  regeneration, one slot serializes production/use; multiple slots permit
  lookahead. These caches are used by forward, adjoint, and normal execution.
- `per_readout_gather=:pipeline` overlaps voxel-distributed setup downloads
  and host writes using two pinned buffers per GPU. `:synchronous` uses a
  blocking gather. This choice does not change single-device setup.
- `per_readout_host_cache_bytes=0` is a nonnegative host budget for complete
  spatial blocks in regeneration mode. A fixed, evenly spaced subset of
  readouts is materialized during setup, shared by worker caches, and reused.
  Q/Z and model maps are additional storage outside this budget.

# Execution, communication and sample batching

Use `arrayType=Array` for CPU execution or `CuArray` for CUDA. `gpus=[0]`
contains unique zero-based CUDA-visible IDs; it must be nonempty.
`first(gpus)` is the primary GPU for solver vectors. The public constructor
has no separate `primary_gpu` keyword. Request at least two IDs for
`:channel`, `:readout`, or `:rank`, all of which require CUDA:

- `normal_distribution=:auto` (default) selects `:rank` with `schedule=:coil_rank`
  for multiple GPUs with `normal_method=:standard` and `normal_options.fft=:vkfft_pruned`.
  This requires a supported 3D Float32 shared basis, a full ADC batch and the
  native kernels. An explicit schedule takes precedence. Otherwise `:auto`
  selects `:single`. A scheduled CGNR solve requires a zero initial image.
- `:single` uses the CPU or the primary GPU.
- `:channel` divides coils, retaining complete shared factors on each active
  worker. Independent factors can instead use the selected per-readout
  storage scheme. This mode does not partition shared-rank columns.
- `:readout` divides independent readouts and requires per-readout layout;
  each worker retains all coil maps. Workers sum contributions from disjoint
  observation rows.
- `:rank` divides shared temporal/spatial columns and coil-map storage while
  retaining complete host master factors. It requires shared layout and
  either voxel-distributed ordinary rSVD with Gram finalization or adaptive
  global-H setup. At most
  `min(length(gpus),shared_rank,nCha)` workers are used. For coils split across
  workers, the host sums partial forward signals and broadcasts the result to
  those workers before weighting and the adjoint. This retains
  the cross-rank terms of `Aᴴ Wᴴ W A`. Image contributions are also summed
  through host buffers. For the full-batch pruned rank path, optional
  `normal_options.schedule` accepts `:balanced` (disjoint columns),
  `:coil_rank` (fewer participating devices per coil), `:coil_rank_compact`
  (fewer copies of the factors) or `:coil_rank_batched` (four coils per FFT).
  With `:coil_rank_batched`, each secondary GPU shares its first four-coil
  batch with the primary GPU and processes any remaining batches locally.
  This schedule uses at most `nCha÷4+1` workers and needs at least two modes,
  a multiple of four coils and sufficient `coefficient_cache_bytes` per GPU.
  Specify `normal_distribution=:rank` without
  a schedule to keep the original partition. Channel/readout normal products stage
  image broadcasts and reductions through the host.

By default, channel/readout workers initialize on the first normal request.
Selected adjoint paths reuse them afterward. A standalone forward uses the
parent's single-device path. Rank mode and `channel_storage=:local` initialize
workers on the first forward, adjoint or normal request. With a
pruned rank schedule, fixed-rank Packed24 W-CUR can prepare the FFT grids
during basis construction and deploy the workers after the basis audit.
The four-coil schedule also prepares pinned transfer buffers and charges
them to the host budget. An explicit `max_memory_bytes` or insufficient
free memory keeps initialization lazy.
Allow at least one Julia default thread per active
GPU worker, and a coordinator thread where possible.

`normal_sample_batch_size=12_000_000` must be positive in every mode, but only
rank execution uses it. Its effective size is
`min(nSam*nDyn,normal_sample_batch_size)`, in sample/readout points per coil.
It bounds sample workspaces, not full temporal-factor columns, spatial
factors, coil maps, image/NFFT grids, solver vectors, complete input/output
data, or setup allocations. Smaller batches repeat transforms and transfers.

For rank sharding, setting `normal_sample_batch_size=nSam*nDyn` uses one batch.
To use the experimental pruned FFT on each rank worker, also pass
`normal_options=(fft=:vkfft_pruned, native_ptx=..., vkfft_library=...)` with
`normal_method=:standard`. This requires a full batch, the NonuniformFFTs 0.9.6
CUDA backend and 3D Float32 shared factors. The workers share one interpolation
table per device between forward and adjoint. See `deps/pruned_fft/README.md`.

With the default NFFT.jl 0.14.3 GPU plans, use a full batch or a divisor of
`nSam*nDyn`: the current node-update path does not update all output-shape
metadata for a shorter final batch. The optional NonuniformFFTs backend
supports variable-length nodes; select the backend before construction and
keep it fixed while the operator is in use. See
[Multi-GPU execution](@ref MultiGPU) for configuration and memory tradeoffs.

# Result, weighting and resources

The result is a `HighOrderLowRankOp` with element type `Complex{T}` and shape
`(nSam*nDyn*nCha, prod(grid.matrixSize))`. Forward data order matches
`vec(data)` for data shaped `(nSam,nDyn,nCha)`: samples vary fastest, then
readouts, then coils. Image vectors cover the full grid; the forward ignores
masked-out voxels and the adjoint sets them to zero.

For shared layout, `q` has shape `(nSam*nDyn,shared_rank)` and `basis` has
shape `(nVox,shared_rank)`. For per-readout layout, `q` has shape
`(nSam*nDyn,L_rank)` and the logical spatial bank has shape
`(nVox,L_rank*nDyn)`. Regeneration stores that bank implicitly.

Rank mode and `channel_storage=:local` keep `q`, `basis` and `csm` on the host.
Solver vectors reside on the primary GPU. The allocating expression `op*x` follows
`q` and therefore returns a host vector. `mul!` accepts a preallocated GPU
output. For CUDA `recon_HOOp`, place data and raw weights on the primary GPU.
With `channel_storage=:local` or a pruned rank schedule, CGNR with
`NoNormalization()` also accepts a CPU data matrix and raw weights.
Use a zero initial image for this host input path and for all scheduled
rank solves.

`recon_HOOp` receives raw weights `w` and constructs `Aᴴ diag(abs2(w)) A`.
A direct optimized `normalOperator(op,D)` instead expects real, nonnegative
weights already representing `WᴴW`, identical for each coil. For `:channel`,
`:readout`, or `:rank`, release the cached distributed backend before changing
these normal weights and create a fresh view. Standard `:single` execution
has no such owned backend; batched `:single` execution caches weights too.
Positive semidefiniteness of the data normal alone does not establish the
positive-definite conditions needed for the usual CG convergence guarantee.

The parent owns distributed workers, plans, and workspaces. By default,
`recon_HOOp` releases that backend in `finally`; it retains the parent's
factors and source cache. For direct use, or `release_backend=false`, call
`close(op)` in a `finally` block. `close(op)` also closes the parent's
streaming/regeneration cache; closing a derived normal view alone does not.
Factor arrays and any parent-resident plan remain referenced by the parent,
so closing is not equivalent to dropping the entire operator. Later use can
rebuild owned resources; obtain fresh normal views after release.

The operator and its views share mutable workspaces and are not reentrant.
When replacing a large operator, close it and drop old references before
constructing the replacement; `@rebuild_HOOp` provides this sequence for a
plain variable. See [Resource ownership](@ref Resources) for details.

Additional construction options are disabled by default. Set
`shared_readout_count` together with `shared_fit_samples` to train the shared
space on representative readouts and refit coefficients for **all** original
time samples. Setting only `shared_fit_samples` uses all readouts for training.
`shared_basis_report=Ref{Any}()` records the selections, fit condition and
sampled phase errors. The seven-time-point selection proxy and sampled audits
do not certify full-time coverage or image error.

`global_basis_rank` selects a fixed final shared rank instead of
`global_basis_tol`. Optional `global_basis_weights` are real nonnegative
**D = WᴴW**, with length `nSam*nDyn`; they are not squared again.
`global_basis_coil_weighting=true` additionally uses summed CSM energy.
These weights define only the compression metric, not reconstruction weights.
They use blocked FP64 Grams and the actual spatial Gram. Existing unweighted
`global_basis_tol` calls retain their original implementation. Direct Shared methods
reject post-validation compression and sampled rSVD options.

`normal_method=:standard` with empty options preserves existing execution. Opt into `:batched`
for shared 3D Float32 CUDA factors with the optional NonuniformFFTs backend;
`normal_coil_batch_size` may be 2, 4 or 8 (default 8). It uses Julia CUDA
kernels and batched cuFFT, without native CUDA binaries or VkFFT. Both
`:single` and `:channel` distributions are supported. This changes execution,
not factors, FFT sizes or NUFFT support. Batch size trades memory for speed.
`normal_options=(;)` keeps Julia kernels and cuFFT. The experimental
`normal_options=(fft=:vkfft_pruned, native_ptx=..., vkfft_library=...,
coefficient_cache_bytes=...)` explicitly selects native/pruned execution;
resource files must already exist. The coefficient budget is per worker and
zero disables the optional batched cache. See `deps/pruned_fft/README.md` for local build
and validation requirements. For pruned multi-GPU `:channel` execution, add
`channel_storage=:local` to keep host masters and allocate only each worker's
own coil maps alongside a full copy of the shared factors. This path also
supports `gather=:cooperative` with a four-coil batch and a matching PTX.
The parent owns this lazy backend even in `:single` mode; `close(op)` releases
it. Bare adjoints still apply Aᴴ, with any weighting supplied by the caller.

`verbose=false` suppresses optional setup progress and diagnostic timing;
some constructor information is still logged unconditionally. Execution cost
and memory feasibility depend on the data, rank, backend and hardware.
"""
function HighOrderLowRankOp(
    grid              :: Grid{T}                                                             ,
    kspha             :: AbstractArray{T, 3}                                                 , 
    times             :: AbstractArray{T, 2}                                                 ;
    method            :: Symbol                    = :incremental_shared                     ,
    strategy          :: Union{Nothing,Symbol}     = nothing                                 ,
    policy            :: Union{Nothing,Symbol}     = nothing                                 ,
    fieldmap          :: AbstractArray{T}          = zeros(T, grid.matrixSize...)            , 
    csm               :: AbstractArray{Complex{T}} = ones(Complex{T}, grid.matrixSize..., 1) , 
    mask              :: AbstractArray{Bool}       = trues(grid.matrixSize...)               ,
    concomitant                                    = nothing                                 ,
    recon_terms       :: Union{Nothing,AbstractString} = nothing                            ,
    k_nominal         :: AbstractArray{T, 3}       = kspha[2:4, :, :]                        ,
    
    arrayType         :: Type{<:AbstractArray}     = Array                                   ,
    gpus              :: Vector{Int}               = [0]                                     ,
    L_rank            :: Int                       = 15                                      , 
    rsvd_seed         :: Int                       = 1234                                    ,
    rsvd_chunk        :: Int                       = 4096                                    , 
    rsvd_oversample   :: Int                       = 5                                       ,
    rsvd_finalize     :: Symbol                    = :svd                                    ,
    rsvd_backend      :: Symbol                    = :auto                                   ,
    rsvd_distribution :: Symbol                    = :auto                                   ,
    per_readout_storage:: Symbol                   = :gpu                                    ,
    per_readout_cache_size:: Int                   = 5                                       ,
    per_readout_gather:: Symbol                    = :pipeline                               ,
    per_readout_host_cache_bytes:: Int             = 0                                       ,
    shared_rank_max   :: Union{Nothing,Int}        = nothing                                 ,
    shared_basis_tol  :: T                         = T(1e-2)                                 , 
    shared_noadd_check::Bool                       = false                                   ,
    global_basis_tol  :: Union{Nothing,T}          = nothing                                 ,
    global_basis_rank :: Union{Nothing,Int}         = nothing                                 ,
    global_basis_weights                            = nothing                                 ,
    global_basis_coil_weighting :: Bool              = false                                   ,
    shared_readout_count :: Union{Nothing,Int}       = nothing                                 ,
    shared_fit_samples :: Union{Nothing,Int}         = nothing                                 ,
    shared_basis_report :: Union{Nothing,Ref}        = nothing                                 ,
    epsilon_H         :: Union{Nothing,Real}        = nothing                                 ,
    adaptive_options  :: NamedTuple                = (;)                                     ,
    joint_snapshots   :: Int                       = 256                                     ,
    joint_samples     :: Int                       = 512                                     ,
    joint_roi_tol     :: Union{Nothing,T}          = nothing                                 ,
    joint_basis_report:: Union{Nothing,Ref}        = nothing                                 ,
    normal_distribution:: Symbol                   = :auto                                   ,
    normal_method     :: Symbol                    = :standard                               ,
    normal_coil_batch_size :: Int                  = 8                                       ,
    normal_options    :: NamedTuple                = (;)                                     ,
    normal_sample_batch_size:: Int                 = 12_000_000                              ,
    nfft_center_correction :: Bool                 = true                                    ,
    verbose           :: Bool                      = false                                   ,   
    ) where T <: AbstractFloat

    layout = lowrank_layout(method, strategy, policy, shared_rank_max)
    (; basis_layout, use_joint_basis, use_joint_adaptive_basis, weighted_cur) = layout

    nX, nY, nZ = grid.nX, grid.nY, grid.nZ
    nTerm, nSam, nDyn = size(kspha)
    nCha = size(csm)[end]
    nCol = prod(grid.matrixSize)
    nVox = sum(mask)

    fieldmap = ndims(fieldmap) == 2 ? reshape(fieldmap, nX, nY, 1) : fieldmap
    csm      = ndims(csm) == 3      ? reshape(csm, nX, nY, 1, nCha) : csm
    mask     = ndims(mask) == 2     ? reshape(mask, nX, nY, 1) : mask

    @info "HighOrderLowRankOp Setup: ArrayType=$arrayType, nRow=$(nSam*nCha*nDyn), nCol=$nCol, nVox in mask=$nVox, gpus=$gpus"

    @assert nTerm              in [9, 16]       "kspha must have 9 or 16 terms (row) for up to 2nd or 3rd order terms"
    size(k_nominal) == (3, nSam, nDyn) ||
        throw(DimensionMismatch("k_nominal must have size $((3, nSam, nDyn)), got $(size(k_nominal))"))
    @assert size(fieldmap)     == (nX, nY, nZ)  "FieldMap must have same size as $((nX, nY, nZ)) in grid"
    @assert size(csm)[1:3]     == (nX, nY, nZ)  "Coil-SensitivityMap must have same size as $((nX, nY, nZ)) in grid"
    @assert size(mask)         == (nX, nY, nZ)  "Mask must have same size as $((nX, nY, nZ)) in grid"
    @assert size(times)        == (nSam, nDyn)  "times must have size $((nSam, nDyn))"

    normal_distribution, normal_options = lowrank_normal_options(
        normal_distribution, normal_method, normal_options, gpus)
    is_rank_batched(normal_options) && validate_rank_batch_coils(nCha)
    (; local_channels, host_master) = lowrank_storage_options(arrayType, basis_layout;
        rsvd_finalize, rsvd_backend, rsvd_distribution, normal_distribution, normal_sample_batch_size,
        normal_method, normal_coil_batch_size, normal_options, per_readout_storage,
        per_readout_host_cache_bytes, per_readout_cache_size, per_readout_gather)
    (; sampled_shared, recompress) = lowrank_basis_options(T, layout, nSam, nDyn;
        shared_readout_count, shared_fit_samples, global_basis_rank, global_basis_tol,
        global_basis_weights, global_basis_coil_weighting, joint_basis_report, epsilon_H,
        joint_roi_tol, adaptive_options, rsvd_chunk)
    execution = lowrank_execution(T, arrayType, gpus, layout, (nX, nY, nZ), nSam, nDyn, nCol;
        recompress, normal_method, normal_distribution, normal_coil_batch_size, normal_options,
        normal_sample_batch_size, rsvd_distribution, rsvd_backend, rsvd_finalize,
        shared_noadd_check, per_readout_storage)
    (; is_gpu, primary_gpu, rsvd_backend, use_distributed_rsvd) = execution
    if is_gpu && !weighted_cur CUDA.device!(primary_gpu) end
    
    if verbose && use_joint_basis
        @info("Direct Shared execution configuration", primary_gpu=is_gpu ? primary_gpu : nothing,
            snapshots=joint_snapshots, samples=joint_samples, normal_distribution)
    elseif verbose
        @info(
            "rSVD execution configuration",
            backend=rsvd_backend,
            distribution=use_distributed_rsvd ? :voxel : :single,
            gpus=gpus,
            primary_gpu=is_gpu ? primary_gpu : nothing,
            normal_distribution,
        )
    end

    geometry = lowrank_geometry(grid, nTerm)
    input_budget = if weighted_cur
        check_weighted_cur_input_budget(T, is_gpu ? gpus : Int[], size(kspha), nCha, nVox, nCol,
            geometry.residual_term_range, concomitant, adaptive_options, joint_basis_report)
    end
    scheduled = normal_distribution === :rank && haskey(normal_options, :schedule)
    fixed = get(adaptive_options, :fixed_rank, nothing)
    pipeline_packed = weighted_cur && scheduled && get(adaptive_options, :spatial_storage, :dense) === :packed24
    prepare_workers = pipeline_packed && !isnothing(fixed) && isnothing(get(adaptive_options, :max_memory_bytes, nothing))
    # The four-coil workers can start planning as soon as the mask and nodes are known.
    if prepare_workers && is_rank_batched(normal_options) && isnothing(concomitant) &&
            csm isa Array{Complex{T},4} && fieldmap isa Array && times isa Matrix && kspha isa Array &&
            mask isa Union{Array,BitArray} && grid.x isa Vector && grid.y isa Vector && grid.z isa Vector
        kspha = prep_kspha(kspha, k_nominal, nTerm; recon_terms)
        mask_idx_host = Int32.(findall(vec(mask)))
        inputs = (; kspha, mask_idx_host, csm, grid, times, fieldmap)
    else
        inputs = lowrank_inputs(grid, kspha, times, k_nominal, mask, csm, fieldmap,
            geometry.residual_term_range; recon_terms, concomitant)
        (; kspha, csm_host, fieldmap_host, times_host, mask_idx_host, bf_err_host, kspha_err_host) = inputs
    end
    @info "nSam=$nSam, nVox=$nVox, nDyn=$nDyn, nTerm=$nTerm, nCha=$nCha"

    (; effective_shared_rank_max, rsvd_chunk) = lowrank_basis_limits(T, layout, nSam, nDyn, nVox;
        L_rank, rsvd_chunk, rsvd_oversample, global_basis_tol, verbose)
    if basis_layout === :per_readout
        q, basis = per_readout_basis(
            times_host, fieldmap_host, bf_err_host, kspha_err_host;
            arrayType, gpus, L_rank, rsvd_seed, rsvd_chunk, rsvd_oversample,
            rsvd_finalize, rsvd_backend, use_distributed_rsvd, verbose,
            host_storage=per_readout_storage === :cpu,
            gather_mode=per_readout_gather,
            regenerate=per_readout_storage === :regenerate,
            host_cache_bytes=per_readout_host_cache_bytes,
        )
        shared_rank = L_rank
        shared_errors = T[]
    elseif use_joint_adaptive_basis
        build = (prepared, extra_host_bytes) -> global_shared_basis(T, layout, prepared;
            arrayType, gpus, host_master, pipeline_packed, extra_host_bytes,
            effective_shared_rank_max, epsilon_H, rsvd_seed, rsvd_chunk, adaptive_options,
            joint_basis_report, verbose)
        if prepare_workers
            return setup_pipelined_rank_operator(build, inputs, geometry, fixed, L_rank;
                input_budget, gpus, normal_options, normal_sample_batch_size, nfft_center_correction,
                joint_basis_report, verbose)
        end
        q, basis, shared_rank, shared_errors = build(inputs, 0)
    elseif use_joint_basis
        q, basis, joint_report = joint_spatial_basis(
            times_host, fieldmap_host, bf_err_host, kspha_err_host;
            arrayType, rank_max=effective_shared_rank_max, tol=shared_basis_tol,
            snapshots=joint_snapshots, sample_count=joint_samples, chunk_size=rsvd_chunk,
            seed=rsvd_seed, roi_tol=joint_roi_tol, report_ref=joint_basis_report, verbose,
        )
        shared_rank = joint_report.rank
        shared_errors = joint_report.audit_errors
    elseif sampled_shared
        q, basis, shared_errors, sampled_report = sampled_shared_spatial_basis(
            times_host, fieldmap_host, bf_err_host, kspha_err_host;
            arrayType, gpus, readout_count=shared_readout_count, sample_count=shared_fit_samples,
            L_rank, rank_max=effective_shared_rank_max, tol=shared_basis_tol,
            seed=rsvd_seed, chunk_size=rsvd_chunk, oversample=rsvd_oversample,
            finalize=rsvd_finalize, backend=rsvd_backend, distributed=use_distributed_rsvd,
            no_add_check=shared_noadd_check, verbose)
        shared_rank = size(basis, 2)
        if is_gpu CUDA.device!(primary_gpu) end
        q = host_master ? Array(q) : (q isa arrayType ? q : arrayType(q))
        basis = host_master ? Array(basis) : (basis isa arrayType ? basis : arrayType(basis))
        isnothing(shared_basis_report) || (shared_basis_report[] = sampled_report)
    elseif use_distributed_rsvd
        q_host, basis_host, shared_rank, shared_errors = distributed_incremental_basis(
            times_host, fieldmap_host, bf_err_host, kspha_err_host;
            gpus, L_rank, rsvd_seed, rsvd_chunk, rsvd_oversample, rsvd_backend,
            effective_shared_rank_max, shared_basis_tol, shared_noadd_check, verbose)
        if verbose @info("Multi-GPU rSVD workspace released", setup_gpus=gpus, operator_gpu=primary_gpu) end
        CUDA.device!(primary_gpu)
        q = host_master ? q_host : arrayType(q_host)
        basis = host_master ? basis_host : arrayType(basis_host)
    else
        if is_gpu
            CUDA.device!(primary_gpu)
        end
        q, basis, shared_rank, shared_errors = incremental_shared_basis(
            times_host, fieldmap_host, bf_err_host, kspha_err_host;
            arrayType, L_rank, rsvd_seed, rsvd_chunk, rsvd_oversample, rsvd_finalize, rsvd_backend,
            effective_shared_rank_max, shared_basis_tol, verbose)
    end

    # The incremental merge produces an orthonormal spatial basis up to roundoff.
    # Optionally rotate it using the eigensystem of qᴴq and discard weak global
    # directions.  This is an *additional* error relative to the already shared-
    # compressed representation, not an estimate of the total model error.
    if recompress
        coil_weights = global_basis_coil_weighting ? shared_coil_weights(csm_host) : nothing
        q, basis, global_compression = global_recompress_shared_basis(q, basis,
            isnothing(global_basis_tol) ? zero(T) : global_basis_tol;
            rank=global_basis_rank, weights=global_basis_weights, coil_weights)
        shared_rank = global_compression.rank
        if verbose @info(
            "Global shared-basis recompression complete",
            pre_rank=global_compression.pre_rank,
            post_rank=global_compression.rank,
            additional_relative_error=global_compression.relative_error,
            basis_orthogonality_error=global_compression.basis_orthogonality_error,
            global_basis_tol,
        ) end
        if sampled_shared && shared_basis_report !== nothing
            temporal, spatial = incremental_phase_matrices(times_host, fieldmap_host, bf_err_host, kspha_err_host)
            audit = shared_basis_phase_check(q, basis, temporal, spatial;
                exclude_voxels=sampled_report.fit_indices)
            shared_basis_report[] = merge(sampled_report,
                (; compression=global_compression, compressed_phase_check=audit, rank=shared_rank))
        end
    end

    return setup_lowrank_operator(grid, q, basis, csm_host, mask_idx_host, kspha, geometry;
        arrayType, gpus, basis_layout, L_rank, shared_rank, shared_errors,
        per_readout_storage, per_readout_cache_size, nfft_center_correction,
        normal_distribution, normal_method, normal_options, normal_coil_batch_size, normal_sample_batch_size,
        host_master, local_channels, weighted_cur, joint_basis_report, verbose)
end
