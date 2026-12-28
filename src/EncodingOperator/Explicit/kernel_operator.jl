
"""
    CUDAExplicitOp

CUDA kernel implementation of the explicit MRI encoding model. Its ordinary
forward/adjoint use the same phase, normalization, mask and sample/coil ordering
as [`HighOrderExplicitOp`](@ref). `backend=:legacy` keeps solver vectors on the host;
resident backends keep them on the primary GPU and own reusable workspaces.
See the constructor for backend-specific restrictions.
"""
mutable struct CUDAExplicitOp{T,F1,F2,S<:AbstractVector{T},O} <: HighOrderExplicitOp{T}
    nrow       :: Int
    ncol       :: Int
    symmetric  :: Bool
    hermitian  :: Bool
    prod!      :: F1
    tprod!     :: Nothing
    ctprod!    :: F2
    nprod      :: Int
    ntprod     :: Int
    nctprod    :: Int
    Mv         :: S         # Dynamically adapted CPU/GPU Vector
    Mtu        :: S         # Dynamically adapted CPU/GPU Vector
    gpu_operator :: O       # Resident single-/multi-GPU implementation, or nothing
end
LinearOperators.storage_type(op::CUDAExplicitOp) = typeof(op.Mv)

"""
    CUDAExplicitOp(op::HOOp{T}) where T

Wrap an existing internal high-order operator, delegating forward, adjoint,
normal construction and resource release to it. This is the adapter used by
the resident constructors; ordinary callers should use the grid/trajectory
constructor. The wrapper shares its operand's storage and lifetime.
"""
function CUDAExplicitOp(op::HOOp{T}) where {T}
    return CUDAExplicitOp{T,typeof(op.prod!),typeof(op.ctprod!),typeof(op.Mv),typeof(op)}(
        op.nrow, op.ncol, op.symmetric, op.hermitian,
        op.prod!, nothing, op.ctprod!, 0, 0, 0, op.Mv, op.Mtu, op)
end

# Delegate normal construction once; the returned normal uses the original
# resident workspace directly, with no wrapper in its iteration path.
function LinearOperatorCollection.normalOperator(
    op::CUDAExplicitOp{T,F1,F2,S,O}, weights=nothing; kwargs...,
) where {T,F1,F2,S,O<:HOOp}
    return LinearOperatorCollection.normalOperator(op.gpu_operator, weights; kwargs...)
end

function Base.close(op::CUDAExplicitOp)
    backend = op.gpu_operator
    isnothing(backend) && return nothing
    with_gpu_cleanup() do release
        release(close, backend)
        # Five-argument mul! can replace the borrowed handles with scratch
        # owned by this wrapper. Square operators use one vector for both.
        if op.Mv isa CuArray && op.Mv !== backend.Mv
            release(CUDA.unsafe_free!, op.Mv)
        end
        if op.Mtu isa CuArray && op.Mtu !== backend.Mtu && op.Mtu !== op.Mv
            release(CUDA.unsafe_free!, op.Mtu)
        end
        op.Mv = backend.Mv
        op.Mtu = backend.Mtu
    end
    return nothing
end

mutable struct ExplicitKernelWorkspace{T<:AbstractFloat}
    gpu_id   :: Int
    voxels   :: UnitRange{Int}
    x        :: CuVector{Complex{T}}
    csm      :: CuMatrix{Complex{T}}
    fieldmap :: CuVector{T}
    bf       :: CuMatrix{T}
    times    :: CuVector{T}
    kspha    :: CuMatrix{T}
    signal   :: CuMatrix{Complex{T}}
    image    :: CuVector{Complex{T}}
end

function split_highorder_voxel_ranges(nVox::Int, nGPU::Int)
    nGPU <= nVox || throw(ArgumentError("number of GPUs must not exceed number of masked voxels"))
    nBase, nExtra = divrem(nVox, nGPU)
    ranges = Vector{UnitRange{Int}}(undef, nGPU)
    first_voxel = 1
    for i = 1:nGPU
        nLocal = nBase + (i <= nExtra)
        ranges[i] = first_voxel:first_voxel + nLocal - 1
        first_voxel += nLocal
    end
    return ranges
end

function ExplicitKernelWorkspace(gpu_id::Int, voxels::UnitRange{Int}, ::Type{T}, nSam::Int, nCha::Int, nChaPad::Int, times, kspha, fieldmap, bf, csm) where {T<:AbstractFloat}
    CUDA.device!(gpu_id)
    nLocal = length(voxels)
    csm_local = zeros(Complex{T}, nLocal, nChaPad)
    @views csm_local[:, 1:nCha] .= csm[voxels, :]
    return ExplicitKernelWorkspace{T}(gpu_id, voxels, CUDA.zeros(Complex{T}, nLocal), CuArray(csm_local), CuArray(fieldmap[voxels]), CuArray(bf[voxels, :]), CuArray(times), CuArray(kspha), CUDA.zeros(Complex{T}, nSam, nChaPad), CUDA.zeros(Complex{T}, nLocal))
end

function run_highorder_gpu_tasks!(f, workspaces)
    tasks = [Threads.@spawn begin CUDA.device!(workspace.gpu_id); f(workspace) end for workspace in workspaces]
    foreach(fetch, tasks)
    return nothing
end


"""
    CUDAExplicitOp(grid::Grid{T},
        kspha::AbstractArray{T, 2},
        times::AbstractVector{T};
        fieldmap::AbstractArray{T} = zeros(T, grid.matrixSize...),
        csm::AbstractArray{Complex{T}} = ones(Complex{T}, grid.matrixSize..., 1),
        mask::AbstractArray{Bool} = trues(grid.matrixSize...),
        concomitant = nothing,
        recon_terms::Union{Nothing, AbstractString} = nothing,
        k_nominal::AbstractArray{T, 2} = kspha[2:4, :],
        kspha_dt = nothing,
        nBlock::Int64 = 50,
        arrayType::Type{<:AbstractArray} = CuArray,
        gpus::Vector{Int} = [0],
        backend::Symbol = :legacy,
        block_size::Int = 320,
        phase_backend::Symbol = :kernel,
        gemm_backend::Symbol = :cublas,
        phase_cache_bytes::Integer = 0,
        forward_threads::Int = 256,
        adjoint_threads::Int = 512,
        verbose::Bool = false) where T <: AbstractFloat

# Description

Construct a `CUDAExplicitOp` that explicitly evaluates the MRI high-order
Fourier encoding operator.

# Arguments

* `grid::Grid{T}`                      - Cartesian reconstruction grid.
* `kspha::AbstractArray{T, 2}`         - [nTerm, nSam], coefficients of field
  dynamics. `nTerm` must be `9` (up to second order) or `16` (up to third
  order).
* `times::AbstractVector{T}`           - [nSam], sampling time points.

# Keywords

* `fieldmap::AbstractArray{T}`          - [nX, nY, nZ], off-resonance map.
  [nX, nY] is accepted when `nZ == 1`.
* `csm::AbstractArray{Complex{T}}`      - [nX, nY, nZ, nCha], complex coil
  sensitivity maps. [nX, nY, nCha] is accepted when `nZ == 1`.
* `mask::AbstractArray{Bool}`           - [nX, nY, nZ], reconstruction mask.
  [nX, nY] is accepted when `nZ == 1`.
* `concomitant`                        - Optional [4, nSam] time-integrated
  phase coefficients in cycles/m² for `z²`, `x²+y²`, `xz`, and `yz`.
  Coordinates are in metres in the same frame and origin as the coefficients.
  The default is `nothing`. Independent of `recon_terms`; ignored when
  `kspha_dt` is supplied for delay estimation.
* `recon_terms::Union{Nothing, AbstractString}` - Binary order-selection
  string. Use three digits for `nTerm == 9` and four digits for
  `nTerm == 16`; the digits select zeroth-, first-, second-, and third-order
  terms. The default is `"111"` or `"1111"`.
* `k_nominal::AbstractArray{T, 2}`      - [3, nSam], nominal first-order
  trajectory ordered as [kx, ky, kz]. It replaces the measured first-order
  coefficients when first-order error is disabled by `recon_terms`.
* `kspha_dt`                            - [nTerm, nSam], optional time
  derivative of the field-dynamic coefficients.
* `nBlock::Int64`                       - Number of trajectory blocks used by
  the derivative path to limit temporary memory.
* `arrayType::Type{<:AbstractArray}`     - Compute backend. The kernel
  implementation requires `CuArray` (the default); solver vectors stay on the
  CPU with `backend=:legacy` and on the first selected GPU with resident backends.
* `gpus::Vector{Int}`                   - Zero-based CUDA device IDs.
  One ID selects single-GPU execution; multiple IDs select multi-GPU execution.
  IDs are relative to `CUDA_VISIBLE_DEVICES` when it filters the device list.
* `backend::Symbol`                    - `:legacy` (default) preserves the
  original voxel-distributed kernels and CPU solver storage. `:direct`,
  `:blocked`, `:cached`, and `:cached_full` use persistent GPU solver storage;
  multiple GPUs split sample rows. `:blocked` reuses one phase block in both
  products of the weighted normal. Cached modes retain all local phase rows;
  `:cached_full` also applies them in a single GEMM per forward/adjoint.
* `block_size::Int`                    - Sample rows per resident phase block;
  default `320`. Unlike `nBlock`, this is a block size, not a block count.
* `phase_backend::Symbol`              - `:kernel` (default) fuses phase and
  complex exponential; `:gemm` uses real GEMM followed by the exponential.
* `gemm_backend::Symbol`               - `:cublas` (default) explicitly calls
  cuBLAS; `:auto` retains generic `mul!` dispatch for comparison.
* `phase_cache_bytes::Integer`         - Per-GPU complex phase cache budget
  with `backend=:blocked`; default `0` disables caching. Complete sample
  blocks are cached up to the budget. Other model, scratch, solver, and library
  storage is additional. Insufficient memory raises an error without resizing.
* `forward_threads`, `adjoint_threads` - Resident direct-kernel thread counts;
  defaults `256` and `512`. Float64 adjoints are capped at `128`.
* `verbose::Bool`                       - Print progress information; default
  is `false`.

The ordinary operator has size `(nSam*nCha, prod(grid.matrixSize))` and
complex element type `Complex{T}`. Use metres, seconds, Hz and integrated
cycles/m^p coefficients, as for [`HighOrderExplicitOp`](@ref).

With `kspha_dt`, only the forward callback evaluates the derivative model;
the adjoint remains the ordinary encoding adjoint. Do not use that object for
adjoint-based solves or normal products. The legacy Float64 adjoint can exceed
the CUDA register budget with its fixed launch configuration; resident direct
Float64 adjoints use the stated 128-thread cap. This is a current implementation
limitation, not a guarantee that legacy Float64 works on every GPU.

Resident backends accept host model inputs. Pass GPU data and weights to
`recon_HOOp`; the first entry of `gpus` owns the solver vectors. Call `close(op)`
after all derived normal operators are no longer used. The workspaces are not
reentrant. `kspha_dt` requires `backend=:legacy`.
"""
function CUDAExplicitOp(
    grid        :: Grid{T}                                                             ,
    kspha       :: AbstractArray{T, 2}                                                 , 
    times       :: AbstractVector{T}                                                   ;
    fieldmap    :: AbstractArray{T}          = zeros(T, grid.matrixSize...)            , 
    csm         :: AbstractArray{Complex{T}} = ones(Complex{T}, grid.matrixSize..., 1) , 
    mask        :: AbstractArray{Bool}       = trues(grid.matrixSize...)               ,
    concomitant                              = nothing                                 ,
    recon_terms :: Union{Nothing,AbstractString} = nothing                            ,
    k_nominal   :: AbstractArray{T, 2}       = kspha[2:4, :]                           ,
    kspha_dt                                 = nothing                                 ,
    nBlock      :: Int64                     = 50                                      , 
    arrayType   :: Type{<:AbstractArray}     = CuArray                                 ,
    gpus        :: Vector{Int}               = [0]                                     ,
    backend     :: Symbol                    = :legacy                                 ,
    block_size  :: Int                       = 320                                     ,
    phase_backend :: Symbol                  = :kernel                                 ,
    gemm_backend :: Symbol                   = :cublas                                 ,
    phase_cache_bytes :: Integer             = 0                                       ,
    forward_threads :: Int                   = 256                                     ,
    adjoint_threads :: Int                   = 512                                     ,
    verbose     :: Bool                      = false                                   , 
    ) where {T<:AbstractFloat}

    arrayType <: CuArray || throw(ArgumentError("CUDAExplicitOp requires arrayType=CuArray"))
    isempty(gpus) && throw(ArgumentError("gpus must contain at least one CUDA device id"))
    length(unique(gpus)) == length(gpus) || throw(ArgumentError("gpus contains duplicate device ids: $gpus"))
    all(id -> 0 <= id < length(collect(CUDA.devices())), gpus) || throw(ArgumentError("invalid visible GPU ID"))

    if backend !== :legacy
        backend in (:direct, :blocked, :cached, :cached_full) || throw(ArgumentError("unknown explicit backend $backend"))
        isnothing(kspha_dt) || throw(ArgumentError("kspha_dt requires backend=:legacy"))
        constructor = length(gpus) == 1 ? ExplicitGPUOp : ExplicitMultiGPUOp
        op = constructor(grid, kspha, times; gpus, fieldmap, csm, mask,
            concomitant, recon_terms, k_nominal, backend, block_size, phase_backend,
            gemm_backend, phase_cache_bytes, forward_threads, adjoint_threads)
        return CUDAExplicitOp(op)
    end
    iszero(phase_cache_bytes) || throw(ArgumentError("phase_cache_bytes requires backend=:blocked"))

    nX, nY, nZ = grid.nX, grid.nY, grid.nZ
    nTerm, nSam = size(kspha)
    nCha = size(csm)[end]
    nRow = nSam * nCha
    nCol = prod(grid.matrixSize)
    nVox = sum(mask)

    fieldmap = ndims(fieldmap) == 2 ? reshape(fieldmap, nX, nY, 1) : fieldmap
    csm      = ndims(csm) == 3      ? reshape(csm, nX, nY, 1, nCha) : csm
    mask     = ndims(mask) == 2     ? reshape(mask, nX, nY, 1) : mask

    @info "CUDAExplicitOp nRow=$nRow [nSam*nCha=$nSam*$nCha], nCol=$nCol [prod(matrixSize=$((nX,nY,nZ))], nVox in mask=$nVox, gpus=$gpus"

    @assert nTerm              in [9, 16]       "kspha must have 9 or 16 terms (row) for up to 2nd or 3rd order terms"
    @assert size(k_nominal, 1) == 3             "k_nominal must have 3 terms (row) for kx, ky, kz"
    @assert size(fieldmap)     == (nX, nY, nZ)  "FieldMap must have same size as $((nX, nY, nZ)) in grid"
    @assert size(csm)[1:3]     == (nX, nY, nZ)  "Coil-SensitivityMap must have same size as $((nX, nY, nZ)) in grid"
    @assert size(mask)         == (nX, nY, nZ)  "Mask must have same size as $((nX, nY, nZ)) in grid"
    
    mask     = vec(mask)                               # [prod(MatrixSize)]

    # prepare data 
    kspha    = prep_kspha(kspha, k_nominal, nTerm; recon_terms=recon_terms)
    csm      = reshape(csm, :, nCha)[mask.!=0, :]      # [nVox, nCha]
    fieldmap = vec(fieldmap)[mask.!=0]                 # [nVox]

    # divide the calculation into blocks (nBlock) to avoid memory overflow
    nBlock = nBlock > nSam  ? nSam  : nBlock  # nBlock must be <= k
    n      = nSam ÷ nBlock                    # number of sampless per block
    parts  = [n for i=1:nBlock]               # number of samples per block
    parts  = [1+n*(i-1):n*i for i=1:nBlock]
    if nSam%nBlock!= 0
        push!(parts, n*nBlock+1:nSam)
    end
    
    # compute basis functions (spherical harmonics)
    bf = basisfunc_spha(grid.x[mask.!=0], grid.y[mask.!=0], grid.z[mask.!=0], collect(1:nTerm))
    bf, kspha = prep_concomitant(bf, kspha, grid, mask; concomitant=isnothing(kspha_dt) ? concomitant : nothing)
    nTerm = size(kspha, 1)

    nVox > 0 || throw(ArgumentError("mask must contain at least one voxel"))
    nChaPad = 32 * cld(nCha, 32)
    ranges = split_highorder_voxel_ranges(nVox, length(gpus))
    warn_if_insufficient_gpu_worker_threads(length(gpus); operation=:explicit_highorder_kernel)
    workspace_tasks = [Threads.@spawn ExplicitKernelWorkspace(gpus[i], ranges[i], T, nSam, nCha, nChaPad, times, kspha, fieldmap, bf, csm) for i in eachindex(gpus)]
    workspaces = ExplicitKernelWorkspace{T}[fetch(task) for task in workspace_tasks]
    forward_partial = zeros(Complex{T}, nSam, nCha)

    if isnothing(kspha_dt)
        func_prod = (res,xm)->begin
            values = explicit_kernel_forward(xm, mask, workspaces, forward_partial, nSam, nCha, nTerm, nVox; verbose=verbose)
            copyto!(res, values)
            res
        end
    else # for calculation of Bx (2023, https://doi.org/10.1002/mrm.29460)
        @assert size(kspha_dt) == size(kspha) "kspha_dt must have same size as kspha"
        func_prod = (res,xm)->begin
            values = explicit_array_derivative(xm, mask, bf, nVox, nSam, nCha, kspha, kspha_dt, times, fieldmap, csm; nBlock=nBlock, parts=parts, use_gpu=false, verbose=verbose)
            copyto!(res, values)
            res
        end
    end
    func_ctprod = (res,ym)->begin
        values = explicit_kernel_adjoint(ym, mask, workspaces, nSam, nCha, nTerm, nVox; verbose=verbose)
        copyto!(res, values)
        res
    end

    Mv = Mtu = Vector{Complex{T}}(undef, 0)
    
    return CUDAExplicitOp{Complex{T},typeof(func_prod),typeof(func_ctprod),typeof(Mv),Nothing}(
                        nRow, nCol, 
                        false, false,
                        func_prod, nothing, func_ctprod,
                        0, 0, 0, 
                        Mv, Mtu, nothing)
end


"""
    Forward operator for CUDAExplicitOp
"""
function explicit_kernel_forward(
    x               :: AbstractVector{T},
    mask            :: AbstractVector{Bool},
    workspaces      :: AbstractVector{<:ExplicitKernelWorkspace{D}},
    forward_partial :: Matrix{Complex{D}},
    nSam            :: Int64,
    nCha            :: Int64,
    nTerm           :: Int64,
    nVox            :: Int64;
    verbose         :: Bool = false,
    ) where {D<:AbstractFloat, T<:Union{Real,Complex}}
    if verbose @info "Explicit CUDA prod" end
    t_total = @elapsed begin
        x_masked = Vector(x)[mask]
        out = zeros(Complex{D}, nSam, nCha)
        run_highorder_gpu_tasks!(workspaces) do workspace
            copyto!(workspace.x, 1, x_masked, first(workspace.voxels), length(workspace.voxels))
            run_kernel_prod_workspace!(workspace.signal, workspace.x, workspace.csm, workspace.times, workspace.fieldmap, workspace.bf, workspace.kspha, nSam, nCha, nTerm, length(workspace.voxels))
            CUDA.device_synchronize(; blocking=true)
        end
        for workspace in workspaces
            CUDA.device!(workspace.gpu_id)
            copyto!(forward_partial, 1, workspace.signal, 1, length(forward_partial))
            out .+= forward_partial
        end
        out ./= sqrt(nVox)
    end
    if verbose println("runtime: $(round(t_total, digits=5)) [s]") end
    return vec(out)
end


"""
    Adjoint of explicit_kernel_forward
"""
function explicit_kernel_adjoint(
    y          :: AbstractVector{T},
    mask       :: AbstractVector{Bool},
    workspaces :: AbstractVector{<:ExplicitKernelWorkspace{D}},
    nSam       :: Int64,
    nCha       :: Int64,
    nTerm      :: Int64,
    nVox       :: Int64;
    verbose    :: Bool = false,
    ) where {D<:AbstractFloat, T<:Union{Real,Complex}}
    if verbose @info "Explicit CUDA ctprod" end
    t_total = @elapsed begin
        y_matrix = reshape(y, nSam, nCha)
        x_masked = zeros(Complex{D}, nVox)
        run_highorder_gpu_tasks!(workspaces) do workspace
            fill!(workspace.signal, zero(Complex{D}))
            copyto!(workspace.signal, 1, y_matrix, 1, length(y_matrix))
            run_kernel_ctprod!(workspace.image, workspace.signal, workspace.csm, workspace.times, workspace.fieldmap, workspace.bf, workspace.kspha, nSam, nCha, nTerm, length(workspace.voxels))
            CUDA.device_synchronize(; blocking=true)
            copyto!(x_masked, first(workspace.voxels), workspace.image, 1, length(workspace.voxels))
        end
        x_masked ./= sqrt(nVox)
    end
    if verbose println("runtime: $(round(t_total, digits=5)) [s]") end
    x = zeros(Complex{D}, size(mask))
    x[mask] .= x_masked
    return x
end


function Base.adjoint(op::CUDAExplicitOp{T}) where T
  return LinearOperator{T}(
                            op.ncol, 
                            op.nrow, 
                            op.symmetric, 
                            op.hermitian,
                            op.ctprod!, 
                            nothing, 
                            op.prod!; S=LinearOperators.storage_type(op))
end
