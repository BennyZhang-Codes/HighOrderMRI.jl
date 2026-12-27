
struct ExplicitGPUShard{T,O<:ExplicitGPUOp{T}}
    gpu_id::Int
    rows::UnitRange{Int}
    op::O
    input::CuVector{Complex{T}}
    output::CuVector{Complex{T}}
    signal::CuVector{Complex{T}}
    host_image::Vector{Complex{T}}
    host_signal::Matrix{Complex{T}}
end

# Preserve the setup exception even if one of the cleanup steps also fails.
function try_explicit_setup_cleanup(f, args...)
    try
        f(args...)
    catch err
        @warn "Failed to clean up an explicit multi-GPU operator during setup" exception=(err, catch_backtrace())
    end
    return nothing
end

function cleanup_explicit_shard!(op, input, output, signal)
    try_explicit_setup_cleanup(close, op)
    for buffer in (input, output, signal)
        isnothing(buffer) || try_explicit_setup_cleanup(CUDA.unsafe_free!, buffer)
    end
    return nothing
end

function ExplicitGPUShard(gpu_id::Int, rows::UnitRange{Int}, op::ExplicitGPUOp{T}) where {T}
    input = output = signal = nothing
    try
        input = CUDA.zeros(Complex{T}, op.ncol)
        output = CUDA.zeros(Complex{T}, op.ncol)
        signal = CUDA.zeros(Complex{T}, op.nrow)
        return ExplicitGPUShard(gpu_id, rows, op, input, output, signal,
            zeros(Complex{T}, op.ncol), zeros(Complex{T}, length(rows), op.state.nCha))
    catch
        # No shard has reached the coordinator yet. The worker still owns
        # the resident operator and any buffers allocated so far.
        cleanup_explicit_shard!(op, input, output, signal)
        rethrow()
    end
end

function Base.close(shard::ExplicitGPUShard)
    shard.op.state.released && return nothing
    close(shard.op)
    CUDA.unsafe_free!(shard.input)
    CUDA.unsafe_free!(shard.output)
    CUDA.unsafe_free!(shard.signal)
    return nothing
end

mutable struct ExplicitMultiGPUState{T,S<:ExplicitGPUShard{T}}
    primary_gpu::Int
    workers::Vector{DistributedGPUWorker}
    shards::Vector{S}
    completed::Vector{Nothing}
    host_input::Vector{Complex{T}}
    host_output::Vector{Complex{T}}
    host_signal::Matrix{Complex{T}}
    released::Bool
end

"""
    ExplicitMultiGPUOp(grid, kspha, times; gpus, kwargs...)

Internal implementation of `CUDAExplicitOp` with multiple GPUs and a
resident backend. Explicit encoding is split over contiguous sample ranges.
The first device owns CG vectors. Each persistent GPU worker retains the full
masked spatial model and all coils, generates its own phase blocks, and reuses
each block in both products of the weighted normal. Global `1/sqrt(nVox)`
normalization is identical to `ExplicitGPUOp`.

Communication uses reusable host buffers for image broadcast and reduction;
phase matrices never leave their owning GPU. This also works without CUDA peer
access. Forward and adjoint preserve sample-by-coil ordering. Model inputs must
be host arrays. Device IDs refer to the process's CUDA-visible devices.

`backend`, `phase_backend`, `gemm_backend`, `phase_cache_bytes`, and kernel/block settings are passed
to `ExplicitGPUOp`. The operator is not reentrant. Call `close` after
all derived normal operators are no longer needed.

All GPUs retain the full spatial model and all coils. Cached backends must fit
their local sample rows, model, phase-generation workspace, and application
workspace on each GPU individually. The sum of available GPU memory is not a
sufficient feasibility check. Set Julia's thread count before startup; one
thread per worker plus a coordinator is recommended for concurrent submission.

For `backend=:blocked`, `phase_cache_bytes` limits an optional complex phase
prefix on each GPU independently. Remaining sample blocks are regenerated
during applications, preserving the full encoding. The default is zero;
include initialization in one-shot reconstruction timing.
"""
mutable struct ExplicitMultiGPUOp{T,F,G,S<:ExplicitMultiGPUState{T}} <: HOOp{Complex{T}}
    nrow::Int
    ncol::Int
    symmetric::Bool
    hermitian::Bool
    prod!::F
    tprod!::Nothing
    ctprod!::G
    nprod::Int
    ntprod::Int
    nctprod::Int
    Mv::CuVector{Complex{T}}
    Mtu::CuVector{Complex{T}}
    state::S
end

LinearOperators.storage_type(op::ExplicitMultiGPUOp) = typeof(op.Mv)

function explicit_multi_check!(state::ExplicitMultiGPUState, out, input)
    state.released && throw(ArgumentError("operator is closed"))
    out isa CuArray && input isa CuArray || throw(ArgumentError("multi-GPU inputs and outputs must be CuArrays"))
    CUDA.deviceid(CUDA.device(out)) == state.primary_gpu &&
        CUDA.deviceid(CUDA.device(input)) == state.primary_gpu ||
        throw(ArgumentError("inputs and outputs must be on the primary GPU"))
    CUDA.device!(state.primary_gpu)
    return nothing
end

function explicit_multi_forward!(out, state::ExplicitMultiGPUState{T}, input) where {T}
    explicit_multi_check!(state, out, input)
    copyto!(state.host_input, input)
    run_on_workers!(state.completed, state.workers; phase=:explicit_forward) do i
        shard = state.shards[i]
        copyto!(shard.input, state.host_input)
        mul!(shard.signal, shard.op, shard.input)
        copyto!(vec(shard.host_signal), shard.signal)
        return nothing
    end
    for shard in state.shards
        @views state.host_signal[shard.rows, :] .= shard.host_signal
    end
    copyto!(out, vec(state.host_signal))
    return out
end

function explicit_multi_reduce!(out, state::ExplicitMultiGPUState)
    fill!(state.host_output, zero(eltype(state.host_output)))
    for shard in state.shards
        state.host_output .+= shard.host_image
    end
    copyto!(out, state.host_output)
    return out
end

function explicit_multi_adjoint!(out, state::ExplicitMultiGPUState, input)
    explicit_multi_check!(state, out, input)
    copyto!(vec(state.host_signal), input)
    for shard in state.shards
        @views shard.host_signal .= state.host_signal[shard.rows, :]
    end
    run_on_workers!(state.completed, state.workers; phase=:explicit_adjoint) do i
        shard = state.shards[i]
        copyto!(shard.signal, vec(shard.host_signal))
        mul!(shard.output, adjoint(shard.op), shard.signal)
        copyto!(shard.host_image, shard.output)
        return nothing
    end
    return explicit_multi_reduce!(out, state)
end

function explicit_multi_normal!(out, state::ExplicitMultiGPUState, normals, input)
    explicit_multi_check!(state, out, input)
    copyto!(state.host_input, input)
    run_on_workers!(state.completed, state.workers; phase=:explicit_normal) do i
        shard = state.shards[i]
        copyto!(shard.input, state.host_input)
        mul!(shard.output, normals[i], shard.input)
        copyto!(shard.host_image, shard.output)
        return nothing
    end
    return explicit_multi_reduce!(out, state)
end

function ExplicitMultiGPUOp(grid::Grid{T}, kspha::AbstractMatrix{T}, times::AbstractVector{T};
    gpus, fieldmap=zeros(T, grid.matrixSize...), csm=ones(Complex{T}, grid.matrixSize..., 1),
    mask=trues(grid.matrixSize...), concomitant=nothing, k_nominal=kspha[2:4, :], kwargs...,
) where {T<:AbstractFloat}
    ids = Int.(collect(gpus))
    isempty(ids) && throw(ArgumentError("gpus must not be empty"))
    allunique(ids) || throw(ArgumentError("gpus must be unique"))
    all(id -> 0 <= id < length(collect(CUDA.devices())), ids) || throw(ArgumentError("invalid visible GPU ID"))
    nSam = size(kspha, 2)
    length(ids) <= nSam || throw(ArgumentError("each GPU requires at least one sample"))
    length(times) == nSam || throw(DimensionMismatch("times and kspha"))
    size(k_nominal, 2) == nSam || throw(DimensionMismatch("k_nominal and kspha"))
    isnothing(concomitant) || size(concomitant) == (4, nSam) ||
        throw(DimensionMismatch("concomitant must have size (4, $nSam)"))
    nGrid = prod(grid.matrixSize)
    nCha = size(csm, ndims(csm))
    ranges = [fld((i-1)*nSam, length(ids))+1:fld(i*nSam, length(ids)) for i in eachindex(ids)]
    return build_explicit_multi_gpu_op(ids, T, nGrid, nSam, nCha) do i
        rows = ranges[i]
        op = ExplicitGPUOp(grid, kspha[:, rows], times[rows];
            fieldmap, csm, mask, k_nominal=k_nominal[:, rows],
            concomitant=isnothing(concomitant) ? nothing : concomitant[:, rows], kwargs...)
        return ExplicitGPUShard(ids[i], rows, op)
    end
end

function build_explicit_multi_gpu_op(make_shard, ids, ::Type{T}, nGrid, nSam, nCha) where {T}
    previous_device = CUDA.device()
    workers = sizehint!(DistributedGPUWorker[], length(ids))
    shards = Vector{Any}(undef, length(ids))
    completed = Vector{Nothing}(undef, length(ids))
    Mv = Mtu = nothing
    try
        for id in ids
            push!(workers, DistributedGPUWorker(id))
        end
        warn_if_insufficient_gpu_worker_threads(length(ids); operation=:explicit_encoding)
        run_on_workers!(make_shard, shards, workers; phase=:explicit_setup)
        typed_shards = [shard::typeof(first(shards)) for shard in shards]
        CUDA.device!(first(ids))
        state = ExplicitMultiGPUState(first(ids), workers, typed_shards, completed,
            zeros(Complex{T}, nGrid), zeros(Complex{T}, nGrid), zeros(Complex{T}, nSam, nCha), false)
        forward = (out, input) -> explicit_multi_forward!(out, state, input)
        backward = (out, input) -> explicit_multi_adjoint!(out, state, input)
        Mv = CUDA.zeros(Complex{T}, 0)
        Mtu = CUDA.zeros(Complex{T}, 0)
        return ExplicitMultiGPUOp{T,typeof(forward),typeof(backward),typeof(state)}(
            nSam*nCha, nGrid, false, false, forward, nothing, backward, 0, 0, 0, Mv, Mtu, state)
    catch
        isnothing(Mv) || try_explicit_setup_cleanup(CUDA.unsafe_free!, Mv)
        isnothing(Mtu) || try_explicit_setup_cleanup(CUDA.unsafe_free!, Mtu)
        # No jobs are submitted until all workers have started. After that,
        # successful shards own their buffers even if the coordinator fails.
        if length(workers) == length(ids)
            try_explicit_setup_cleanup() do
                run_on_workers!(completed, workers; phase=:explicit_setup_cleanup) do i
                    if isassigned(shards, i)
                        shard = shards[i]
                        cleanup_explicit_shard!(shard.op, shard.input, shard.output, shard.signal)
                    end
                    return nothing
                end
            end
        end
        try_explicit_setup_cleanup(shutdown_distributed_workers!, workers)
        try_explicit_setup_cleanup(CUDA.device!, previous_device)
        rethrow()
    end
end

function Base.adjoint(op::ExplicitMultiGPUOp{T}) where {T}
    return LinearOperator{Complex{T}}(op.ncol, op.nrow, false, false,
        op.ctprod!, nothing, op.prod!; S=CuVector{Complex{T}})
end

function LinearOperatorCollection.normalOperator(op::ExplicitMultiGPUOp{T}, weights=nothing; kwargs...) where {T}
    state = op.state
    state.released && throw(ArgumentError("operator is closed"))
    diagonal = explicit_normal_diagonal(T, weights, size(state.host_signal)...)
    results = Vector{Any}(undef, length(state.shards))
    run_on_workers!(results, state.workers; phase=:explicit_normal_setup) do i
        shard = state.shards[i]
        return LinearOperatorCollection.normalOperator(shard.op, diagonal[shard.rows, :])
    end
    normals = [result::typeof(first(results)) for result in results]
    CUDA.device!(state.primary_gpu)
    normal = (out, input) -> explicit_multi_normal!(out, state, normals, input)
    return LinearOperator{Complex{T}}(op.ncol, op.ncol, false, true,
        normal, nothing, normal; S=CuVector{Complex{T}})
end

"""
    explicit_gpu_normal(op::ExplicitMultiGPUOp;
        weights = nothing)

Construct the sample-distributed explicit GPU data normal `Aᴴ D A`, with
`D = abs2.(weights)`. `nothing` selects unit weights. Raw weights have one
entry per sample or per sample and coil. Workers operate on disjoint sample
rows and their image contributions are summed. The result shares the parent
operator's workers and workspaces; finish using it before `close(op)`.
Regularization is applied separately by the solver.
"""
function explicit_gpu_normal(op::ExplicitMultiGPUOp; weights=nothing)
    return LinearOperatorCollection.normalOperator(op, weights===nothing ? nothing : abs2.(weights))
end

function Base.close(op::ExplicitMultiGPUOp)
    state = op.state
    state.released && return nothing
    try
        run_on_workers!(state.completed, state.workers; phase=:explicit_close) do i
            close(state.shards[i])
            return nothing
        end
    finally
        shutdown_distributed_workers!(state.workers)
        state.released = true
        CUDA.device!(state.primary_gpu)
    end
    return nothing
end
