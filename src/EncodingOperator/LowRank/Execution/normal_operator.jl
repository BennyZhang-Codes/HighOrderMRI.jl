export release_highorder_normal_backend!


"""
A lightweight normal-operator view whose multi-GPU resources are owned by its
parent `HighOrderLowRankOp`.
"""
mutable struct HighOrderLowRankNormalOp{
    T<:AbstractFloat,
    F,
    S<:AbstractVector{Complex{T}},
    P<:HighOrderLowRankOp{T},
} <: AbstractLinearOperator{Complex{T}}
    nrow      :: Int
    ncol      :: Int
    symmetric :: Bool
    hermitian :: Bool
    prod!     :: F
    tprod!    :: Nothing
    ctprod!   :: Nothing
    nprod     :: Int
    ntprod    :: Int
    nctprod   :: Int
    Mv        :: S
    Mtu       :: S
    parent    :: P
end


LinearOperators.storage_type(op::HighOrderLowRankNormalOp) = typeof(op.Mv)
Base.eltype(::HighOrderLowRankNormalOp{T}) where {T} = Complex{T}


function normal_weights2(op :: HighOrderLowRankOp{T}, weights) where {T<:AbstractFloat}
    nPoint = op.nSam * op.nDyn
    weights === nothing && return ones(T, nPoint)

    raw = weights isa LinearOperatorCollection.WeightingOp ? weights.weights : weights
    raw isa AbstractVector || throw(ArgumentError("the optimized normal backend requires a WeightingOp, an AbstractVector, or nothing"))

    nWeight = length(raw)
    expected_repeated = nPoint * op.nCha
    nWeight in (nPoint, expected_repeated) || throw(DimensionMismatch("normal weights must have length $nPoint or $expected_repeated; got $nWeight"))

    first_segment = Vector{eltype(raw)}(undef, nPoint)
    copyto!(first_segment, @view raw[1:nPoint])

    if nWeight == expected_repeated
        segment = similar(first_segment)
        rtol = T(8) * sqrt(eps(T))
        atol = T(8) * eps(T)
        for c = 2:op.nCha
            rows = ((c - 1) * nPoint + 1):(c * nPoint)
            copyto!(segment, @view raw[rows])
            check_normal_weights(T, segment)
            isapprox(segment, first_segment; rtol, atol) || throw(ArgumentError("the multi-GPU normal backend requires identical weights for every channel"))
        end
    end

    return lowrank_normal_diagonal(T, first_segment)
end


function lowrank_normal_diagonal(::Type{T}, diagonal) where T<:AbstractFloat
    check_normal_weights(T, diagonal)
    imag_scale = maximum(abs, imag.(diagonal); init=zero(T))
    real_scale = maximum(abs, real.(diagonal); init=zero(T))
    tolerance = T(64) * eps(T) * max(real_scale, one(T))
    imag_scale <= tolerance || throw(ArgumentError("weights passed to normalOperator must already represent WᴴW and therefore be real"))

    weights2 = T.(real.(diagonal))
    minimum(weights2; init=zero(T)) >= -tolerance || throw(ArgumentError("weights passed to normalOperator must already represent non-negative WᴴW",))
    return max.(weights2, zero(T))
end


function highorder_normal_view(
    parent   :: HighOrderLowRankOp{T},
    normal_op:: MultiGPUHighOrderNormalOp{T},
) where {T<:AbstractFloat}
    state = normal_op.state
    product = (y, x) -> multi_gpu_normal_prod!(y, state, x)
    empty_vector = similar(parent.Mv, Complex{T}, 0)
    nGrid = prod(parent.grid_size)

    return HighOrderLowRankNormalOp(
        nGrid,
        nGrid,
        false,
        true,
        product,
        nothing,
        nothing,
        0,
        0,
        0,
        empty_vector,
        empty_vector,
        parent)
end


function ensure_highorder_normal_backend!(
    op       :: HighOrderLowRankOp{T},
    weights2 :: Union{Nothing,Vector{T}},
) where {T<:AbstractFloat}
    backend = op.normal_backend
    backend.distribution === :rank && return ensure_rank_shared_backend!(op, weights2)
    (backend.distribution in (:channel, :readout) ||
        (backend.distribution === :single && backend.method === :batched)) ||
        error("unsupported high-order normal backend configuration")

    local_channel_storage(backend.options) && CUDA.device!(backend.primary_gpu)
    cached = backend.operator
    if cached !== nothing
        cached isa MultiGPUHighOrderNormalOp || error("invalid cached normal backend")
        cached.state.released && error("the cached multi-GPU normal backend was released; call release_highorder_normal_backend! before rebuilding")
        weights2 === nothing && return cached
        if backend.weights2 === nothing
            # A bare forward/adjoint created the plans before a weighted normal.
            state = cached.state
            run_on_workers!(Vector{Nothing}(undef, length(state.workers)), state.workers; phase=:channel_weights) do i
                copyto!(state.shards[i].weights2, weights2)
                nothing
            end
            backend.weights2 = copy(weights2)
        end
        isequal(backend.weights2, weights2) || throw(ArgumentError(
            "this HighOrderLowRankOp already owns a normal backend with different weights; " *
            "call release_highorder_normal_backend!(op) before rebuilding it",
        ))
        return cached
    end

    normal_op = MultiGPUHighOrderNormalOp(
        op,
        weights2 === nothing ? ones(T, op.nSam*op.nDyn) : weights2;
        gpus=backend.distribution === :single ? [backend.primary_gpu] : backend.gpus,
        distribution=backend.distribution === :single ? :channel : backend.distribution,
        verbose=backend.verbose,
        method=backend.method,
        coil_batch_size=backend.coil_batch_size,
        options=backend.options,
        _weights_are_squared=true,
    )
    backend.operator = normal_op
    backend.weights2 = isnothing(weights2) ? nothing : copy(weights2)
    return normal_op
end


function LinearOperatorCollection.normalOperator(
    op      :: HighOrderLowRankOp{T},
    weights = nothing;
    kwargs...,
) where {T<:AbstractFloat}
    backend = op.normal_backend
    if backend.distribution === :single && backend.method === :standard
        return standard_normal_operator(op, weights)
    end

    isempty(kwargs) || @debug("Ignoring normalOperator keyword arguments for the multi-GPU HighOrderLowRankOp", kwargs)
    weights2 = normal_weights2(op, weights)
    normal_op = ensure_highorder_normal_backend!(op, weights2)
    return highorder_normal_view(op, normal_op)
end


"""
    release_highorder_normal_backend!(op::HighOrderLowRankOp)

Release a low-rank parent's owned backend and clear its cached normal weights.
This applies to `:channel`, `:readout`, `:rank`, and the optional batched
`:single` path. Standard `:single` execution has no such owned backend.
Return `nothing`.
Repeated calls after release are harmless.

Complete factor arrays remain owned by `op`; this function also retains the
parent's per-readout streaming/regeneration queue. Use `close(op)` to close
that queue as well. A later use of the parent can recreate resources lazily.
Derived normal views share the backend: stop using old views before release
and obtain a fresh view afterwards. Release before changing distributed normal
weights. Workspaces are not reentrant; do not release during an active product.

This is explicit lifecycle management, not an assurance that every allocation
failure during construction is recoverable. CUDA memory pools may retain freed
capacity for reuse.
"""
function release_highorder_normal_backend!(op::HighOrderLowRankOp)
    backend = op.normal_backend
    normal_op = backend.operator
    normal_op === nothing && return nothing

    try
        release_multi_gpu_normal_operator!(normal_op)
    finally
        backend.operator = nothing
        backend.weights2 = nothing
    end
    return nothing
end


# The parent owns the distributed plans and workspaces. Closing a view must not
# invalidate other views created from the same HighOrderLowRankOp.
Base.close(::HighOrderLowRankNormalOp) = nothing
function Base.close(op::HighOrderLowRankOp)
    try
        release_highorder_normal_backend!(op)
    finally
        op.readout_cache === nothing || release_per_readout_cache!(op.readout_cache)
    end
    return nothing
end
