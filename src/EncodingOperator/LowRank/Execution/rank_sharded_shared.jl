"""GPU-owned rank and coil blocks for the shared high-order representation."""
mutable struct RankSharedShard{T<:AbstractFloat,P<:AbstractNFFTPlan{T},S<:AbstractMatrix{Complex{T}},E}
    gpu_id       :: Int
    ranks        :: UnitRange{Int}
    channels     :: UnitRange{Int}
    q            :: CuMatrix{Complex{T}}
    basis        :: S
    csm          :: CuMatrix{Complex{T}}
    coil         :: CuVector{Complex{T}}
    mask_idx     :: CuVector{Int32}
    weights2     :: CuVector{T}
    sqrt_weights :: CuVector{Complex{T}}
    nfftplan     :: Union{Nothing,P}
    grid_size    :: Tuple
    rows         :: UnitRange{Int}
    workspace    :: MultiGPUHighOrderNormalWorkspace{T}
    execution    :: E
    released     :: Bool
end

function validate_rank_pruned(T, dims, npoint, batch)
    T === Float32 && length(dims) == 3 && dims[3] > 1 ||
        throw(ArgumentError("pruned rank execution requires 3D Float32 factors"))
    batch >= npoint || throw(ArgumentError("pruned rank execution requires normal_sample_batch_size >= nSam*nDyn"))
    return nothing
end

function rank_pruned_workspace(plan, mask_idx, options)
    throw(ArgumentError("pruned rank execution requires the NonuniformFFTs CUDA backend"))
end


mutable struct RankSharedState{T<:AbstractFloat,S<:RankSharedShard{T},A}
    schedule     :: A
    pipeline     :: Union{Nothing,RankSharedPipeline}
    workers      :: Vector{DistributedGPUWorker}
    shards       :: Vector{S}
    primary_gpu  :: Int
    nVox         :: Int
    nGrid        :: Int
    nPoint       :: Int
    nCha         :: Int
    batch_size   :: Int
    nodes        :: Matrix{T}
    weights2     :: Vector{T}
    csm_host     :: Matrix{Complex{T}}
    mask_host    :: Vector{Int32}
    mask_idx     :: CuVector{Int32}
    primary_input:: CuVector{Complex{T}}
    primary_sum  :: CuVector{Complex{T}}
    host_input   :: Vector{Complex{T}}
    host_coil    :: Vector{Complex{T}}
    host_signal  :: Vector{Complex{T}}
    host_signals :: Vector{Vector{Complex{T}}}
    host_outputs :: Vector{Vector{Complex{T}}}
    completed    :: Vector{Nothing}
    released     :: Bool
end


mutable struct RankSharedNormalOp{T,F,S<:AbstractVector{Complex{T}},State<:RankSharedState{T}} <: AbstractLinearOperator{Complex{T}}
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
    state     :: State
end

LinearOperators.storage_type(op::RankSharedNormalOp) = typeof(op.Mv)
Base.eltype(::RankSharedNormalOp{T}) where {T} = Complex{T}


function fold_rank_shared_phases!(q::Matrix{Complex{T}}, kspha, nodes, shape, nVox, center) where {T}
    # Use the same GPU pointwise phase/normalization operations as the resident
    # operator, but upload a bounded number of temporal columns at a time.
    zeroth_phase = CuArray(vec(kspha[1:1, :, :]))
    zeroth = exp.(Complex{T}(0, T(2π)) .* zeroth_phase)
    CUDA.unsafe_free!(zeroth_phase)
    phase = zeroth
    if center
        center_phase = CuArray(lowrank_center_phase(nodes, shape))
        correction = exp.(Complex{T}(0, T(2π)) .* center_phase)
        phase = zeroth .* correction
        CUDA.unsafe_free!(center_phase)
        CUDA.unsafe_free!(correction)
        CUDA.unsafe_free!(zeroth)
    end
    try
        scale = inv(sqrt(T(nVox)))
        for r in axes(q, 2)
            column = CuArray(@view q[:, r:r])
            try
                column .*= scale .* reshape(phase, :, 1)
                copyto!(q, (r-1)*size(q,1)+1, column, 1, size(q,1))
            finally
                CUDA.unsafe_free!(column)
            end
        end
        CUDA.synchronize()
    finally
        CUDA.unsafe_free!(phase)
    end
    return nothing
end


function rank_shared_ranges(n::Int, nWorker::Int; primary_worker::Union{Nothing,Int}=1)
    primary_worker === nothing && return balanced_channel_ranges(n, nWorker)
    1 <= primary_worker <= nWorker || throw(ArgumentError("invalid primary worker"))
    nWorker == 1 && return [1:n]
    # Reserve CG memory only when the primary also performs encoding.
    counts = [length(r) for r in balanced_channel_ranges(n-1, nWorker-1)]
    insert!(counts, primary_worker, 1)
    ranges = UnitRange{Int}[]
    first_rank = 1
    for count in counts
        push!(ranges, first_rank:(first_rank+count-1))
        first_rank += count
    end
    return ranges
end


function rank_shared_channel_ranges(nCha, ranks, nVox, nPoint, nGrid; primary_worker::Union{Nothing,Int}=1)
    nWorker = length(ranks)
    counts = ones(Int, nWorker)
    coil_bytes = nVox*sizeof(ComplexF32)
    # Relative byte costs suffice here; all factors use the same precision.
    costs = [length(r)*(nVox+nPoint)*sizeof(ComplexF32)+coil_bytes for r in ranks]
    # Four CG state vectors, RHS/output allowance and primary image reduction.
    if primary_worker !== nothing
        costs[primary_worker] += (6nGrid+2nVox)*sizeof(ComplexF32)
    end
    for _ in (nWorker+1):nCha
        worker = argmin(costs)
        counts[worker] += 1
        costs[worker] += coil_bytes
    end
    ranges = UnitRange{Int}[]
    first_channel = 1
    for count in counts
        push!(ranges, first_channel:(first_channel+count-1))
        first_channel += count
    end
    return ranges
end


# A grid depends only on the acquisition and mask. Keep ownership here until
# the audited factors have been deployed on the corresponding worker.
function with_rank_plans(f, nodes, mask_idx, dims, gpus, nworker, options)
    # Leave room for the simultaneous phase projection. Allow for an FFT grid up to twice each
    # extent, point records plus scratch, and spatial maps plus mask indices.
    reserve = 64 * prod(big.(dims)) + 160 * big(size(nodes, 2))*size(nodes, 3) + 20 * big(length(mask_idx))
    devices = gpus[1:nworker]
    if any(gpu -> CUDA.device!(CUDA.free_memory, gpu) < 2reserve, devices)
        return f(nothing)
    end
    grids = Any[nothing for _ in devices]
    preparation = Threads.@spawn begin
        @sync for (i, gpu) in enumerate(devices)
            Threads.@spawn CUDA.device!(gpu) do
                plan = plan_nfft(CuArray, reshape(nodes, 3, :), dims; m=3, σ=1.25)
                mask = CuArray(mask_idx)
                try
                    grids[i] = rank_pruned_workspace(plan, mask, options)
                    CUDA.synchronize()
                finally
                    CUDA.unsafe_free!(mask)
                end
            end
        end
        grids
    end
    try
        result = f(preparation)
        wait(preparation)
        return result
    finally
        # Even a failed basis audit must join every plan task. A worker clears
        # its entry only after it takes ownership of the complete workspace.
        wait(preparation; throw=false)
        for (i, gpu) in enumerate(devices)
            isnothing(grids[i]) || CUDA.device!(gpu) do
                close(grids[i])
            end
        end
    end
end


"""
    rank_shared_operator(q, basis, csm, mask_idx, nodes, grid_size, L; gpus, ...)

Restore an already phased and normalized shared representation from host RAM.
The host arrays are also the checkpoint masters. No full factor or CSM is
uploaded to the primary GPU. Workers partition ranks and coils lazily unless
prepared FFT grids are supplied. `gpus` selects encoding workers. Set
`primary_gpu` outside that list to reserve a separate device for CG and image
transfers. This does not truncate either basis.
"""
function rank_shared_operator(
    q::Matrix{Complex{T}}, basis::Union{Matrix{Complex{T}},PackedSpatialBasis{T}}, csm::Matrix{Complex{T}},
    mask_idx::Vector{Int32}, nodes::Array{T,3}, grid_size::Tuple, L::Int;
    gpus::Vector{Int}, primary_gpu::Int=first(gpus),
    sample_batch_size::Int=12_000_000, options::NamedTuple=(;), verbose::Bool=false,
    preparation=nothing,
) where {T<:AbstractFloat}
    isempty(gpus) && throw(ArgumentError("gpus must not be empty"))
    allunique(gpus) || throw(ArgumentError("GPU ids must be distinct"))
    sample_batch_size > 0 || throw(ArgumentError("sample_batch_size must be positive"))
    nSam, nDyn = size(nodes, 2), size(nodes, 3)
    if !isempty(options)
        validate_highorder_normal_options(:standard, options, :rank)
        validate_rank_pruned(T, grid_size, nSam*nDyn, sample_batch_size)
        ngrid = prod(grid_size)
        all(i -> 1 <= i <= ngrid, mask_idx) || throw(ArgumentError("mask index outside the image grid"))
    end
    backend = HighOrderNormalBackend(:rank, copy(gpus), verbose, nothing, nothing, sample_batch_size, primary_gpu)
    backend.options = options
    op = host_shared_operator(q, basis, csm, mask_idx, nodes, grid_size, L, backend)
    if !isnothing(preparation)
        backend.operator = RankSharedNormalOp(op; grids=fetch(preparation))
    end
    return op
end


function host_shared_operator(q::Matrix{Complex{T}}, basis, csm, mask_idx, nodes, grid_size, L, backend) where {T}
    nSam, nDyn = size(nodes, 2), size(nodes, 3)
    nVox, nCha = size(csm)
    size(q, 1) == nSam*nDyn || throw(DimensionMismatch("temporal rows and nodes differ"))
    size(basis) == (nVox, size(q, 2)) || throw(DimensionMismatch("shared factor dimensions differ"))
    length(mask_idx) == nVox || throw(DimensionMismatch("mask and factor rows differ"))
    size(q, 2) > 0 || throw(ArgumentError("the shared basis is empty"))
    CUDA.device!(backend.primary_gpu)
    empty_vector = CuVector{Complex{T}}(undef, 0)
    workspace = HighOrderLowRankWorkspace((CuVector{Complex{T}}(undef, 0) for _ in 1:7)...)
    P = AbstractNFFTPlan{T}
    return HighOrderLowRankOp{T,Nothing,typeof(ctprod!),P,typeof(q),typeof(basis),typeof(csm),typeof(workspace),typeof(empty_vector)}(
        nSam, nVox, nCha, nDyn, L, :shared, :gpu, 1, nothing, q, basis, csm,
        nothing, P[], nodes, mask_idx, grid_size, workspace, backend,
        nSam*nDyn*nCha, prod(grid_size), false, false, prod!, nothing, ctprod!,
        0, 0, 0, empty_vector, empty_vector)
end


function kernel_rank_scatter!(grid, x, basis, r, coil, mask, nVox)
    v = (blockIdx().x - 1)*blockDim().x + threadIdx().x
    if v <= nVox
        @inbounds grid[mask[v]] = x[v] * conj(basis[v, r]) * coil[v]
    end
    return nothing
end

function kernel_rank_accumulate!(x, grid, basis, r, coil, mask, nVox)
    v = (blockIdx().x - 1)*blockDim().x + threadIdx().x
    if v <= nVox
        @inbounds x[v] += grid[mask[v]] * conj(coil[v]) * basis[v, r]
    end
    return nothing
end


function release_rank_shared_shard!(shard::RankSharedShard)
    shard.released && return nothing
    shard.released = true
    CUDA.device!(shard.gpu_id)
    CUDA.device_synchronize(; blocking=true)
    try
        isnothing(shard.execution) || close(shard.execution)
    finally
        shard.nfftplan = nothing
        release_highorder_spatial_basis!(shard.basis)
        for field in (:q, :csm, :coil, :mask_idx, :weights2, :sqrt_weights)
            CUDA.unsafe_free!(getproperty(shard, field))
        end
        for field in fieldnames(typeof(shard.workspace))
            CUDA.unsafe_free!(getproperty(shard.workspace, field))
        end
    end
    return nothing
end


function release_rank_shared_worker!(shard, pipeline, i)
    try
        release_rank_shared_shard!(shard)
    finally
        # Pipeline setup may have completed on only some workers.
        if !isnothing(pipeline) && isassigned(pipeline.workers, i)
            release_rank_slots!(pipeline.workers[i])
        end
    end
    return nothing
end


function RankSharedNormalOp(parent::HighOrderLowRankOp{T}; grids=nothing) where {T<:AbstractFloat}
    backend = parent.normal_backend
    backend.distribution === :rank || throw(ArgumentError("expected rank distribution"))
    nWorker = min(length(backend.gpus), size(parent.q, 2), parent.nCha)
    gpus = backend.gpus[1:nWorker]
    primary_worker = findfirst(==(backend.primary_gpu), gpus)
    schedule = haskey(backend.options, :schedule) ?
        rank_shared_schedule(size(parent.q, 2), parent.nCha, nWorker, backend.options.schedule; primary_worker) : nothing
    ranks = isnothing(schedule) ? rank_shared_ranges(size(parent.q, 2), nWorker; primary_worker) : schedule.ranks
    nPoint, nGrid = parent.nSam*parent.nDyn, prod(parent.grid_size)
    # Scheduled workers stream only their active coils from the host master.
    channels = isnothing(schedule) ?
        rank_shared_channel_ranges(parent.nCha, ranks, parent.nVox, nPoint, nGrid; primary_worker) : fill(1:0, nWorker)
    batch = min(nPoint, backend.sample_batch_size)
    # Fused pad/crop operates directly on the oversampled plan buffer.
    workspace_grid = isempty(backend.options) ? nGrid : 0
    rows = 1:batch
    nodes = reshape(parent.nfft_traj, size(parent.nfft_traj, 1), nPoint)
    dims = lowrank_nfft_dims(parent.grid_size)
    workers = DistributedGPUWorker[]
    shards_any = Vector{Any}(undef, nWorker)
    warn_if_insufficient_gpu_worker_threads(nWorker; operation=:rank_shared_operator)
    pipeline = nothing
    try
        for gpu in gpus
            push!(workers, DistributedGPUWorker(gpu))
        end
        # Allocate the pinned transfer window concurrently with factor upload and
        # plan construction. Always join the allocator before handling a failure.
        preparation = isnothing(schedule) ? nothing : Threads.@spawn CUDA.device!(backend.primary_gpu) do
            RankSharedPipeline(schedule, parent.nVox, nPoint)
        end
        try
            run_on_workers!(shards_any, workers; phase=:rank_shared_setup) do i
                # The rank data are independent of the FFT plan. The upload task
                # owns a separate CUDA stream and must finish before Q is permuted.
                function factors()
                    basis = parent.basis isa PackedSpatialBasis ?
                        _packed_spatial_rank_copy(parent.basis, ranks[i], CuArray) :
                        CuArray(@view(parent.basis[:, ranks[i]]))
                    return CuArray(@view(parent.q[:, ranks[i]])), basis
                end
                upload = isnothing(schedule) ? nothing : Threads.@spawn CUDA.device!(gpus[i]) do
                    local_factors = factors()
                    CUDA.synchronize()
                    local_factors
                end
                local plan, workspace, mask_local
                try
                    plan = isnothing(grids) ? plan_nfft(CuArray, @view(nodes[:, rows]), dims; m=3, σ=1.25) : nothing
                    workspace = MultiGPUHighOrderNormalWorkspace{T}(
                        CUDA.zeros(Complex{T}, workspace_grid), CUDA.zeros(Complex{T}, workspace_grid),
                        CuVector{Complex{T}}(undef, batch), CuVector{Complex{T}}(undef, batch),
                        CuVector{Complex{T}}(undef, batch), CuVector{Complex{T}}(undef, parent.nVox),
                        CUDA.zeros(Complex{T}, parent.nVox))
                    mask_local = isnothing(grids) ? CuArray(parent.mask_idx) : CuVector{Int32}(undef, 0)
                finally
                    isnothing(upload) || wait(upload; throw=false)
                end
                q, basis = isnothing(upload) ? factors() : fetch(upload)
                csm = CuArray(@view(parent.csm[:, channels[i]]))
                coil = CuVector{Complex{T}}(undef, parent.nVox)
                weights2 = CuVector{T}(undef, batch)
                sqrt_weights = CuVector{Complex{T}}(undef, isnothing(schedule) ? batch : 0)
                execution = if !isnothing(grids)
                    grids[i]
                elseif !isempty(backend.options)
                    rank_pruned_workspace(plan, mask_local, backend.options)
                end
                P = isnothing(plan) ? AbstractNFFTPlan{T} : typeof(plan)
                shard = RankSharedShard{T,P,typeof(basis),typeof(execution)}(gpus[i], ranks[i], channels[i], q, basis,
                    csm, coil, mask_local, weights2, sqrt_weights, plan, parent.grid_size, rows, workspace, execution, false)
                isnothing(grids) || (grids[i] = nothing)
                shard
            end
        finally
            isnothing(preparation) || (pipeline = fetch(preparation))
        end
        if !isnothing(pipeline)
            run_on_workers!(pipeline.workers, workers; phase=:rank_pipeline_setup) do i
                shard = shards_any[i]
                prepare_rank_fusion!(shard.execution, shard.q, shard.workspace)
                # The fixed point table and the reshaped FFT buffer now own
                # everything used by the scheduled path.
                shard.nfftplan = nothing
                worker = rank_coil_worker(shard, length(pipeline.partial[i]))
                # The upload stream uses raw pointers to these stream-ordered allocations.
                CUDA.synchronize()
                if !isempty(shard.mask_idx)
                    CUDA.unsafe_free!(shard.mask_idx)
                    shard.mask_idx = CuVector{Int32}(undef, 0)
                end
                worker
            end
        end
        S = typeof(first(shards_any))
        shards = Vector{S}(shards_any)
        CUDA.device!(backend.primary_gpu)
        # The masked input has reached the host before we collect the output.
        primary_input = CuVector{Complex{T}}(undef, parent.nVox)
        primary_sum = isnothing(schedule) ? similar(primary_input) : primary_input
        state = RankSharedState(schedule, pipeline, workers, shards, backend.primary_gpu, parent.nVox, nGrid, nPoint,
            parent.nCha, batch, nodes, isnothing(schedule) ? ones(T, nPoint) : T[], parent.csm, parent.mask_idx,
            CuArray(parent.mask_idx), primary_input, primary_sum, Vector{Complex{T}}(undef, parent.nVox),
            Vector{Complex{T}}(undef, isnothing(schedule) ? parent.nVox : 0),
            Vector{Complex{T}}(undef, isnothing(schedule) ? batch : 0),
            [Vector{Complex{T}}(undef, isnothing(schedule) ? batch : 0) for _ in 1:nWorker],
            [Vector{Complex{T}}(undef, parent.nVox) for _ in 1:nWorker],
            Vector{Nothing}(undef, nWorker), false)
        product = (y, x) -> rank_shared_normal!(y, state, x)
        empty_vector = CuVector{Complex{T}}(undef, 0)
        backend.verbose && @info "Rank-sharded shared operator ready" gpus primary_gpu=backend.primary_gpu ranks channels batch nPoint nVox=parent.nVox
        return RankSharedNormalOp(nGrid, nGrid, false, true, product, nothing, nothing,
            0, 0, 0, empty_vector, empty_vector, state)
    catch
        if !isempty(workers)
            done = Vector{Nothing}(undef, length(workers))
            try
                run_on_workers!(done, workers; phase=:rank_shared_setup_cleanup) do i
                    if isassigned(shards_any, i)
                        release_rank_shared_worker!(shards_any[i], pipeline, i)
                    else
                        CUDA.device_synchronize(; blocking=true)
                    end
                    nothing
                end
            finally
                try
                    shutdown_distributed_workers!(workers)
                finally
                    isnothing(pipeline) || close(pipeline)
                end
                GC.gc(false)
            end
        end
        rethrow()
    end
end


function ensure_rank_shared_backend!(parent::HighOrderLowRankOp{T}, weights2::Union{Nothing,Vector{T}}=nothing) where {T}
    backend = parent.normal_backend
    cached = backend.operator
    if cached === nothing
        cached = RankSharedNormalOp(parent)
        backend.operator = cached
    end
    cached isa RankSharedNormalOp || error("invalid rank-shared backend")
    cached.state.released && error("the rank-shared backend was released")
    if weights2 !== nothing
        if backend.weights2 === nothing
            state = cached.state
            if isnothing(state.pipeline)
                copyto!(state.weights2, weights2)
            else
                # A forward or an unweighted adjoint may have prepared the workers
                # before the first normal view binds its full ADC weights.
                run_on_workers!(state.completed, state.workers; phase=:rank_weights) do i
                    copyto!(state.shards[i].weights2, weights2)
                    nothing
                end
                state.weights2 = copy(weights2)
            end
            backend.weights2 = state.weights2
        else
            isequal(backend.weights2, weights2) || throw(ArgumentError(
                "the owned rank-shared backend already has different weights; close it before rebuilding"))
        end
    end
    return cached
end


function highorder_normal_view(parent::HighOrderLowRankOp{T}, normal::RankSharedNormalOp{T}) where {T}
    CUDA.device!(normal.state.primary_gpu)
    product = (y, x) -> rank_shared_normal!(y, normal.state, x)
    empty_vector = CuVector{Complex{T}}(undef, 0)
    n = prod(parent.grid_size)
    return HighOrderLowRankNormalOp(n, n, false, true, product, nothing, nothing,
        0, 0, 0, empty_vector, empty_vector, parent)
end


# Retain the rank-worker entry point used by standalone executors.
rank_shared_input!(state::RankSharedState, x) = shared_image_input!(state, x)

function shared_image_input!(state, x)
    state.released && error("rank-shared backend was released")
    length(x) in (state.nVox, state.nGrid) || throw(DimensionMismatch("invalid image length"))
    CUDA.device!(state.primary_gpu)
    if x isa CuArray
        CUDA.deviceid(CUDA.device(x)) == state.primary_gpu || throw(ArgumentError("image must reside on the primary GPU"))
        if length(x) == state.nGrid
            @cuda threads=256 blocks=cld(state.nVox, 256) kernel_gather_masked_image!(
                state.primary_input, x, state.mask_idx, state.nVox)
            copyto!(state.host_input, state.primary_input)
        else
            copyto!(state.host_input, x)
        end
    elseif length(x) == state.nGrid
        for v in eachindex(state.mask_host)
            @inbounds state.host_input[v] = x[state.mask_host[v]]
        end
    else
        copyto!(state.host_input, x)
    end
    return nothing
end


function rank_shared_batch!(state::RankSharedState, rows)
    state.released && error("rank-shared backend was released")
    run_on_workers!(state.completed, state.workers; phase=:rank_shared_batch) do i
        shard = state.shards[i]
        if shard.rows != rows
            isnothing(shard.execution) || throw(ArgumentError("pruned rank execution requires a fixed ADC batch"))
            update_nfft_nodes!(something(shard.nfftplan), Matrix(@view state.nodes[:, rows]))
            shard.rows = rows
        end
        copyto!(shard.weights2, 1, state.weights2, first(rows), length(rows))
        nothing
    end
    return nothing
end


function rank_shared_coil!(state::RankSharedState, channel)
    # The immutable checkpoint master already has the same whitened CSM.
    # Avoid downloading it from an owner whose previous adjoint is still queued.
    copyto!(state.host_coil, 1, state.csm_host, (channel-1)*state.nVox+1, state.nVox)
    return nothing
end


function rank_shared_coil!(shard::RankSharedShard, host_coil, channel)
    if channel in shard.channels
        # Reuse this device's inventory without another PCIe upload.
        copyto!(shard.coil, @view shard.csm[:, channel-first(shard.channels)+1])
    else
        copyto!(shard.coil, host_coil)
    end
    return nothing
end


rank_shared_local_forward!(shard::RankSharedShard) = rank_shared_local_forward!(shard, shard.execution)
rank_shared_local_adjoint!(shard::RankSharedShard) = rank_shared_local_adjoint!(shard, shard.execution)

function rank_shared_local_forward!(shard::RankSharedShard{T}, ::Nothing) where {T}
    w, rows = shard.workspace, shard.rows
    signal = @view w.k_signal[1:length(rows)]
    channel = @view w.k_channel[1:length(rows)]
    fill!(channel, zero(Complex{T}))
    dims = lowrank_nfft_dims(shard.grid_size)
    image = reshape(w.grid_forward, dims)
    for r in axes(shard.basis, 2)
        @cuda threads=256 blocks=cld(length(w.x_input), 256) kernel_rank_scatter!(
            w.grid_forward, w.x_input, shard.basis, r, shard.coil, shard.mask_idx, length(w.x_input))
        mul!(signal, something(shard.nfftplan), image)
        @views @. channel += signal * shard.q[rows, r]
    end
    return channel
end


function rank_shared_local_adjoint!(shard::RankSharedShard, ::Nothing)
    w, rows = shard.workspace, shard.rows
    channel = @view w.k_channel[1:length(rows)]
    weighted = @view w.k_weighted[1:length(rows)]
    dims = lowrank_nfft_dims(shard.grid_size)
    image = reshape(w.grid_adjoint, dims)
    for r in axes(shard.basis, 2)
        @views @. weighted = channel * conj(shard.q[rows, r])
        mul!(image, adjoint(something(shard.nfftplan)), weighted)
        @cuda threads=256 blocks=cld(length(w.x_output), 256) kernel_rank_accumulate!(
            w.x_output, w.grid_adjoint, shard.basis, r, shard.coil, shard.mask_idx, length(w.x_output))
    end
    return nothing
end


function rank_shared_sum_range!(output, inputs::NTuple{N}, rows) where {N}
    # Each element keeps the original worker order, including when output
    # aliases the first input. Threads own disjoint contiguous element ranges.
    @inbounds @simd for p in rows
        value = inputs[1][p]
        for i in 2:N
            value += inputs[i][p]
        end
        output[p] = value
    end
    return nothing
end


"""
    rank_shared_sum!(output, inputs, n; ntasks=4)

Sum the first `n` entries of the workers' host buffers in worker order.
Each thread writes a disjoint range, so `output` may alias `inputs[1]`.
"""
function rank_shared_sum!(
    output,
    inputs,
    n;
    ntasks = 4,
    )
    n == 0 && return nothing
    sources = Tuple(inputs)
    nTask = min(ntasks, Threads.nthreads(:default), cld(n, 262_144))
    if nTask == 1
        rank_shared_sum_range!(output, sources, 1:n)
    else
        @sync for i in 1:nTask
            rows = (fld((i-1)*n,nTask)+1):fld(i*n,nTask)
            Threads.@spawn rank_shared_sum_range!(output, sources, rows)
        end
    end
    return nothing
end


function rank_shared_sum_signal!(state::RankSharedState, n)
    rank_shared_sum!(state.host_signal, state.host_signals, n)
    return nothing
end


function rank_shared_collect_image!(output, state::RankSharedState{T}) where {T}
    run_on_workers!(state.completed, state.workers; phase=:rank_shared_image_download) do i
        copyto!(state.host_outputs[i], state.shards[i].workspace.x_output)
        nothing
    end
    return shared_image_output!(output, state)
end


function shared_image_output!(output, state)
    total = first(state.host_outputs)
    length(state.host_outputs) > 1 && rank_shared_sum!(total, state.host_outputs, length(total))
    CUDA.device!(state.primary_gpu)
    if length(output) == state.nVox
        copyto!(output, total)
    elseif length(output) == state.nGrid
        fill!(output, zero(eltype(output)))
        if output isa CuArray
            copyto!(state.primary_sum, total)
            @cuda threads=256 blocks=cld(state.nVox, 256) kernel_scatter_masked_image!(
                output, state.primary_sum, state.mask_idx, state.nVox)
            CUDA.synchronize()
        else
            for v in eachindex(total)
                @inbounds output[state.mask_host[v]] = total[v]
            end
        end
    else
        throw(DimensionMismatch("invalid adjoint image length"))
    end
    return output
end


"""
    rank_shared_normal!(output, state, x)

Apply the weighted normal operator to a masked or full-grid image.
For coil `c`, let `A_cr` denote the contribution from rank block `r`.
Sum the predicted ADC signals across blocks before applying the
squared weights and each local adjoint.

    output = Σ_c Σ_r A_cr' * W² * (Σ_s A_cs * x)

This retains the cross terms between rank blocks even when a coil
is split across GPUs.
"""
function rank_shared_normal!(
    output,
    state :: RankSharedState{T},
    x,
    ) where {T}
    isnothing(state.pipeline) || return rank_pipeline_apply!(output, state, x, nothing)
    shared_image_input!(state, x)
    run_on_workers!(state.completed, state.workers; phase=:rank_shared_normal_input) do i
        w = state.shards[i].workspace
        copyto!(w.x_input, state.host_input)
        fill!(w.x_output, zero(Complex{T}))
        nothing
    end
    for first_point in 1:state.batch_size:state.nPoint
        rows = first_point:min(first_point+state.batch_size-1, state.nPoint)
        n = length(rows)
        rank_shared_batch!(state, rows)
        for c in 1:state.nCha
            rank_shared_coil!(state, c)
            run_on_workers!(state.completed, state.workers; phase=:rank_shared_forward) do i
                shard = state.shards[i]
                rank_shared_coil!(shard, state.host_coil, c)
                signal = rank_shared_local_forward!(shard)
                copyto!(state.host_signals[i], 1, signal, 1, n)
                nothing
            end
            # Each local adjoint needs the sum for this coil and ADC batch.
            rank_shared_sum_signal!(state, n)
            run_on_workers!(state.completed, state.workers; phase=:rank_shared_normal_adjoint) do i
                shard = state.shards[i]
                signal = @view shard.workspace.k_channel[1:n]
                copyto!(signal, 1, state.host_signal, 1, n)
                @views @. signal *= shard.weights2[1:n]
                rank_shared_local_adjoint!(shard)
                nothing
            end
        end
    end
    return rank_shared_collect_image!(output, state)
end


function rank_shared_adjoint!(output, parent::HighOrderLowRankOp{T}, data;
    sqrt_weights=nothing, weighted_rhs=false,
) where {T}
    state = ensure_rank_shared_backend!(parent).state
    return rank_shared_adjoint!(output, state, data; sqrt_weights, weighted_rhs)
end

function rank_shared_adjoint!(output, state::RankSharedState{T}, data;
    sqrt_weights=nothing, weighted_rhs=false,
) where {T}
    state.released && error("rank-shared backend was released")
    if weighted_rhs
        isnothing(state.pipeline) && throw(ArgumentError("weighted RHS requires a scheduled rank backend"))
        isempty(state.weights2) && throw(ArgumentError("bind normal weights before computing the weighted RHS"))
        isnothing(sqrt_weights) || throw(ArgumentError("weighted RHS already uses the normal weights"))
    end
    length(data) == state.nPoint*state.nCha || throw(DimensionMismatch("invalid adjoint data length"))
    sqrt_weights === nothing || length(sqrt_weights) == state.nPoint || throw(DimensionMismatch("invalid sqrt weights"))
    host_data = reshape(data isa CuArray ? Array(data) : data, state.nPoint, state.nCha)
    host_weights = sqrt_weights === nothing ? nothing :
        (sqrt_weights isa Vector{Complex{T}} ? sqrt_weights : Complex{T}.(Array(sqrt_weights)))
    isnothing(state.pipeline) || return rank_pipeline_apply!(output, state, nothing, host_data;
        sqrt_weights=host_weights, weighted_rhs)
    run_on_workers!(state.completed, state.workers; phase=:rank_shared_adjoint_zero) do i
        fill!(state.shards[i].workspace.x_output, zero(Complex{T}))
        nothing
    end
    for first_point in 1:state.batch_size:state.nPoint
        rows = first_point:min(first_point+state.batch_size-1, state.nPoint)
        n = length(rows)
        rank_shared_batch!(state, rows)
        if host_weights !== nothing
            run_on_workers!(state.completed, state.workers; phase=:rank_shared_sqrt_weights) do i
                copyto!(state.shards[i].sqrt_weights, 1, host_weights, first(rows), n)
                nothing
            end
        end
        for c in 1:state.nCha
            rank_shared_coil!(state, c)
            copyto!(@view(state.host_signal[1:n]), @view(host_data[rows, c]))
            run_on_workers!(state.completed, state.workers; phase=:rank_shared_rhs) do i
                shard = state.shards[i]
                rank_shared_coil!(shard, state.host_coil, c)
                signal = @view shard.workspace.k_channel[1:n]
                copyto!(signal, 1, state.host_signal, 1, n)
                if host_weights !== nothing
                    @views @. signal *= shard.sqrt_weights[1:n]
                    @views @. signal *= conj(shard.sqrt_weights[1:n])
                end
                rank_shared_local_adjoint!(shard)
                nothing
            end
        end
    end
    return rank_shared_collect_image!(output, state)
end


function rank_shared_forward!(output, parent::HighOrderLowRankOp{T}, x) where {T}
    state = ensure_rank_shared_backend!(parent).state
    return rank_shared_forward!(output, state, x)
end

function rank_shared_forward!(output, state::RankSharedState{T}, x) where {T}
    length(output) == state.nPoint*state.nCha || throw(DimensionMismatch("invalid forward output length"))
    isnothing(state.pipeline) || return rank_pipeline_apply!(output, state, x, nothing; forward=true)
    shared_image_input!(state, x)
    run_on_workers!(state.completed, state.workers; phase=:rank_shared_forward_input) do i
        copyto!(state.shards[i].workspace.x_input, state.host_input)
        nothing
    end
    result = reshape(output, state.nPoint, state.nCha)
    for first_point in 1:state.batch_size:state.nPoint
        rows = first_point:min(first_point+state.batch_size-1, state.nPoint)
        n = length(rows)
        rank_shared_batch!(state, rows)
        for c in 1:state.nCha
            rank_shared_coil!(state, c)
            run_on_workers!(state.completed, state.workers; phase=:rank_shared_forward) do i
                shard = state.shards[i]
                rank_shared_coil!(shard, state.host_coil, c)
                signal = rank_shared_local_forward!(shard)
                copyto!(state.host_signals[i], 1, signal, 1, n)
                nothing
            end
            rank_shared_sum_signal!(state, n)
            CUDA.device!(state.primary_gpu)
            copyto!(output, (c-1)*state.nPoint+first(rows), state.host_signal, 1, n)
        end
    end
    return output
end


function release_rank_shared_host!(state::RankSharedState{T}) where {T}
    try
        isnothing(state.pipeline) || close(state.pipeline)
    finally
        # A stale normal view can still hold this state. Drop only scratch
        # storage, leaving the parent's host factors, coil maps and nodes intact.
        state.pipeline = nothing
        state.weights2 = T[]
        state.host_input = Complex{T}[]
        state.host_coil = Complex{T}[]
        state.host_signal = Complex{T}[]
        empty!(state.host_signals)
        empty!(state.host_outputs)
        empty!(state.workers)
        empty!(state.shards)
        GC.gc(false)
    end
    return nothing
end


"""
    release_multi_gpu_normal_operator!(normal::RankSharedNormalOp)

Synchronize and release each rank shard on its own GPU. Join the workers
before releasing the primary device buffers and the pipeline's pinned
host memory. The parent operator retains its host factors and coil maps.
"""
function release_multi_gpu_normal_operator!(normal::RankSharedNormalOp{T}) where {T}
    state = normal.state
    state.released && return nothing
    state.released = true
    try
        run_on_workers!(state.completed, state.workers; phase=:rank_shared_release) do i
            release_rank_shared_worker!(state.shards[i], state.pipeline, i)
        end
    finally
        try
            shutdown_distributed_workers!(state.workers)
        finally
            try
                CUDA.device!(state.primary_gpu)
                CUDA.device_synchronize(; blocking=true)
                CUDA.unsafe_free!(state.mask_idx)
                CUDA.unsafe_free!(state.primary_input)
                # Some layouts reuse the input buffer for the reduction.
                state.primary_sum === state.primary_input || CUDA.unsafe_free!(state.primary_sum)
            finally
                release_rank_shared_host!(state)
            end
        end
    end
    return nothing
end

Base.close(normal::RankSharedNormalOp) = release_multi_gpu_normal_operator!(normal)
