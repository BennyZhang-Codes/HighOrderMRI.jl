# Host masters for batched channel execution. Each worker holds all modes and
# only its own contiguous coil range, including the worker on the primary GPU.
function channel_shared_operator(
    q::Matrix{ComplexF32}, basis::Union{Matrix{ComplexF32},PackedSpatialBasis{Float32}},
    csm::Matrix{ComplexF32}, mask_idx::Vector{Int32}, nodes::Array{Float32,3}, grid_size::Tuple, L::Int;
    gpus::Vector{Int}, coil_batch_size::Int=4, options::NamedTuple, verbose::Bool=false,
)
    length(gpus) >= 2 && allunique(gpus) || throw(ArgumentError("local channels require distinct GPUs"))
    length(grid_size) == 3 && last(grid_size) > 1 && size(nodes, 1) == 3 ||
        throw(ArgumentError("local channels require a 3D grid and trajectory"))
    validate_highorder_normal_options(:batched, options, :channel, coil_batch_size)
    local_channel_storage(options) || throw(ArgumentError("expected channel_storage=:local"))
    backend = HighOrderNormalBackend(:channel, copy(gpus), verbose, nothing, nothing)
    backend.method = :batched
    backend.coil_batch_size = coil_batch_size
    backend.options = options
    return host_shared_operator(q, basis, csm, mask_idx, nodes, grid_size, L, backend)
end


function prepare_channel_cache(op, nodes, batch, options)
    plan = plan_nfft(CuArray, nodes, op.grid_size; m=3, σ=1.25, gpu_method=:global_memory)
    mask_idx = CuArray(op.mask_idx)
    try
        cache = prepare_highorder_batched_workspace(plan, size(op.q, 1), mask_idx, op.grid_size, batch; options)
        return (; cache, mask_idx)
    catch
        CUDA.unsafe_free!(mask_idx)
        rethrow()
    end
end


function deploy_channel_shard(op, gpu, channels, weights2, prepared)
    (; cache, mask_idx) = prepared
    n, v = size(op.q, 1), op.nVox
    spatial_bytes = op.basis isa PackedSpatialBasis ?
        sizeof(op.basis.payload) + sizeof(op.basis.scales) : sizeof(op.basis)
    required = sizeof(op.q) + spatial_bytes + sizeof(weights2) +
        sizeof(ComplexF32) * (v * (length(channels) + 2) + 2n * cache.batch)
    reusable = coalesce(CUDA.cached_memory() - CUDA.used_memory(), 0)
    required <= CUDA.free_memory() + reusable ||
        throw(ArgumentError("insufficient memory for channel factors and workspace on GPU $gpu"))

    return with_worker_buffers() do own
        q = own(CuArray(op.q))
        basis = own(op.basis isa PackedSpatialBasis ? _packed_spatial_to_backend(op.basis, CuArray) : CuArray(op.basis))
        csm = own(CuArray(@view op.csm[:, channels]))
        weights = own(CuArray(weights2))
        batched = bind_highorder_batched_workspace(cache, q, basis, csm, weights)
        workspace = MultiGPUHighOrderNormalWorkspace{Float32}(
            (own(CuVector{ComplexF32}(undef, 0)) for _ in 1:5)...,
            own(CuVector{ComplexF32}(undef, v)), own(CuVector{ComplexF32}(undef, v)))
        P = AbstractNFFTPlan{Float32}
        MultiGPUHighOrderNormalShard{Float32,P,typeof(batched),typeof(basis)}(
            gpu, channels, 1:op.nDyn, q, basis, csm, weights, mask_idx, nothing, P[],
            nothing, :shared, op.nSam, op.grid_size, workspace, batched, false)
    end
end


function channel_shared_forward!(data, op, x)
    state = ensure_highorder_normal_backend!(op, nothing).state
    n = size(op.q, 1)
    length(data) == n * op.nCha || throw(DimensionMismatch("invalid forward signal length"))
    check_channel_device(state, data)
    shared_image_input!(state, x)
    # Each worker downloads into a contiguous, disjoint range.
    host = data isa Vector ? data : Vector{eltype(data)}(undef, length(data))
    run_on_workers!(Vector{Nothing}(undef, length(state.workers)), state.workers; phase=:channel_forward) do i
        shard = state.shards[i]
        copyto!(shard.workspace.x_input, state.host_input)
        signal = CuMatrix{eltype(data)}(undef, n, length(shard.channels))
        try
            highorder_batched_forward!(signal, shard.batched_workspace, shard.workspace.x_input)
            copyto!(host, (first(shard.channels)-1)*n+1, signal, 1, length(signal))
        finally
            CUDA.unsafe_free!(signal)
        end
        nothing
    end
    data === host || copyto!(data, host)
    return data
end


function channel_shared_adjoint!(x, op, data)
    state = ensure_highorder_normal_backend!(op, nothing).state
    return multi_gpu_highorder_adjoint!(x, state, data)
end


function check_channel_device(state, a)
    a isa CuArray && CUDA.deviceid(CUDA.device(a)) != state.primary_gpu &&
        throw(ArgumentError("channel vectors must reside on the primary GPU"))
    CUDA.device!(state.primary_gpu)
    return nothing
end
