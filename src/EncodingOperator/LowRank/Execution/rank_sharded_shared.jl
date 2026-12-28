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
    pipeline     :: Union{Nothing,RankSharedPipeline,RankBatchPipeline}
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


function rank_phase_buffer(q, buffer_bytes)
    nt, nr = size(q)
    columns = min(nr, buffer_bytes ÷ (nt * sizeof(eltype(q))))
    if columns > 1
        try
            return CuMatrix{eltype(q)}(undef, nt, columns)
        catch err
            # The FFT plan may have consumed the available memory since the check.
            err isa CUDA.OutOfGPUMemoryError ||
                (err isa CUDA.CuError && err.code == CUDA.ERROR_OUT_OF_MEMORY) || rethrow()
        end
    end
    return CuMatrix{eltype(q)}(undef, nt, 1)
end


function fold_rank_shared_phases!(q::Matrix{Complex{T}}, kspha, nodes, shape, nVox, center;
    buffer_bytes=0) where {T}
    isempty(q) && return nothing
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
    buffer = nothing
    try
        buffer = rank_phase_buffer(q, buffer_bytes)
        nt, nr = size(q)
        width = size(buffer, 2)
        scale = inv(sqrt(T(nVox)))
        for r in 1:width:nr
            offset = 1 + (r-1)*nt
            count = nt * min(width, nr-r+1)
            copyto!(buffer, 1, q, offset, count)
            # A short final block reuses the buffer. Only its valid columns
            # are copied back to the host master.
            buffer .*= scale .* phase
            copyto!(q, offset, buffer, 1, count)
        end
        CUDA.synchronize()
    finally
        isnothing(buffer) || CUDA.unsafe_free!(buffer)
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


# Keep the per-worker grid interface while owning a single transfer pipeline.
mutable struct RankBatchPlans <: AbstractVector{Any}
    grids    :: Vector{Any}
    pipeline :: Union{Nothing,RankBatchPipeline}
end

Base.size(plans::RankBatchPlans) = size(plans.grids)
Base.getindex(plans::RankBatchPlans, i::Int) = plans.grids[i]
function Base.setindex!(plans::RankBatchPlans, grid, i::Int)
    plans.grids[i] = grid
    return plans
end


# Allow for an FFT grid up to twice each extent, point records plus
# scratch, and spatial maps plus mask indices.
function rank_plan_bytes(dims, nt, nv, options)
    grid = 64 * prod(big.(dims))
    extra = is_rank_batched(options) ? 3grid + options.coefficient_cache_bytes : 0
    return grid + 160 * big(nt) + 20 * big(nv) + extra
end

# Grids and transfer buffers depend only on the acquisition, mask and worker
# count. Keep ownership here until deployment of the audited factors.
function with_rank_plans(f, nodes, mask_idx, dims, gpus, nworker, options; host_slack=typemax(Int))
    nt = size(nodes, 2)*size(nodes, 3)
    reserve = rank_plan_bytes(dims, nt, length(mask_idx), options)
    batched = is_rank_batched(options)
    if batched
        pinned = rank_batch_host_bytes(nworker, length(mask_idx), nt)
        (pinned > host_slack || 2pinned > Sys.free_memory()) && return f(nothing)
    end
    devices = gpus[1:nworker]
    if any(gpu -> CUDA.device!(CUDA.free_memory, gpu) < 2reserve, devices)
        return f(nothing)
    end
    grids = Any[nothing for _ in devices]
    plans = batched ? RankBatchPlans(grids, nothing) : grids
    preparation = Threads.@spawn begin
        @sync begin
            if batched
                Threads.@spawn CUDA.device!(first(devices)) do
                    plans.pipeline = RankBatchPipeline(nworker, length(mask_idx), nt)
                end
            end
            for (i, gpu) in enumerate(devices)
                Threads.@spawn CUDA.device!(gpu) do
                    plan = rank_worker_plan(reshape(nodes, 3, :), dims, batched)
                    mask = nothing
                    try
                        mask = CuArray(mask_idx)
                        grids[i] = batched ? prepare_highorder_batched_workspace(plan, nt, mask, dims, 4; options) :
                            rank_pruned_workspace(plan, mask, options)
                        CUDA.synchronize()
                    finally
                        batched && release_rank_batch_plan!(plan)
                        isnothing(mask) || CUDA.unsafe_free!(mask)
                    end
                end
            end
        end
        plans
    end
    completed = false
    try
        result = f(preparation)
        wait(preparation)
        completed = true
        return result
    finally
        # Even a failed basis audit must join every plan task. A worker clears
        # its entry only after it takes ownership of the complete workspace.
        wait(preparation; throw=false)
        release_rank_plans!(plans, devices; setup_failed=!completed)
    end
end


# Unclaimed plans still belong to the constructor. Visit every device even
# if a destructor fails, and preserve the original setup error on unwind.
function release_rank_plans!(plans, devices; setup_failed=false)
    failures = CompositeException()
    for (i, gpu) in enumerate(devices)
        grid = plans[i]
        isnothing(grid) && continue
        try
            CUDA.device!(gpu) do
                plans isa RankBatchPlans ? release_highorder_batched_cache!(grid) : close(grid)
            end
        catch err
            push!(failures, err)
        end
    end
    if plans isa RankBatchPlans && !isnothing(plans.pipeline)
        try
            close(plans.pipeline)
        catch err
            push!(failures, err)
        end
    end
    if !isempty(failures)
        setup_failed || throw(failures)
        @warn "Failed to release unused rank plans during setup" exception=failures
    end
    return nothing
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
        if is_rank_batched(options)
            primary_gpu == first(gpus) || throw(ArgumentError("coil_rank_batched uses the first GPU as primary"))
            rank_worker_count(size(q,2), size(csm,2), length(gpus), options)
        end
        ngrid = prod(grid_size)
        all(i -> 1 <= i <= ngrid, mask_idx) || throw(ArgumentError("mask index outside the image grid"))
    end
    backend = HighOrderNormalBackend(:rank, copy(gpus), verbose, nothing, nothing, sample_batch_size, primary_gpu)
    backend.options = options
    op = host_shared_operator(q, basis, csm, mask_idx, nodes, grid_size, L, backend)
    if preparation isa Task && is_rank_batched(options) && basis isa PackedSpatialBasis
        backend.operator = RankSharedNormalOp(op; pending=preparation)
    elseif !isnothing(preparation)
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


function rank_worker_plan(nodes, dims, batched)
    batched || return plan_nfft(CuArray, nodes, dims; m=3, σ=1.25)
    # Keep the temporary coordinate upload separate from the host master.
    points = CuArray(nodes)
    try
        return plan_nfft(CuArray, points, dims; m=3, σ=1.25, gpu_method=:global_memory)
    finally
        CUDA.unsafe_free!(points)
    end
end

# Only the pinned NonuniformFFTs extension knows the plan's buffer layout.
release_rank_batch_plan!(plan) = nothing


function rank_worker_factors(parent, ranks::UnitRange{Int})
    basis = parent.basis isa PackedSpatialBasis ?
        _packed_spatial_rank_copy(parent.basis, ranks, CuArray) :
        CuArray(@view(parent.basis[:, ranks]))
    q = nothing
    try
        nt = size(parent.q, 1)
        q = CuMatrix{eltype(parent.q)}(undef, nt, length(ranks))
        copyto!(q, 1, parent.q, 1+(first(ranks)-1)*nt, length(q))
        return q, basis
    catch
        release_projection_storage!(q)
        release_projection_storage!(basis)
        rethrow()
    end
end

# Q and Packed24 S are mode-major. A worker also needs four maps per coil batch.
function rank_batch_upload_fits(parent, gpus, ranks, schedule)
    nt, nv = size(parent.q, 1), parent.nVox
    reserve = rank_plan_bytes(parent.grid_size, nt, nv, parent.normal_backend.options)
    mode_bytes = 8 * big(nt) + 6 * big(nv) + 4 * cld(nv, 32)
    return all(eachindex(gpus)) do i
        groups = i == 1 ? length(schedule.batches) : length(schedule.batches[i-1])
        required = reserve + mode_bytes * length(ranks[i]) + 32 * big(nv) * groups
        CUDA.device!(CUDA.free_memory, gpus[i]) >= required
    end
end

function stage_rank_batch(parent, ranks, schedule, i)
    q, basis = rank_worker_factors(parent, ranks)
    csm = nothing
    try
        csm = rank_batch_csm(parent.csm, schedule, i)
        CUDA.synchronize()
        return (; q, basis, csm)
    catch
        release_projection_storage!(q)
        release_projection_storage!(basis)
        release_projection_storage!(csm)
        rethrow()
    end
end

function RankSharedNormalOp(parent::HighOrderLowRankOp{T}; grids=nothing, pending=nothing) where {T<:AbstractFloat}
    backend = parent.normal_backend
    backend.distribution === :rank || throw(ArgumentError("expected rank distribution"))
    batched = is_rank_batched(backend.options)
    nrank = size(parent.q, 2)
    nWorker = rank_worker_count(nrank, parent.nCha, length(backend.gpus), backend.options)
    gpus = backend.gpus[1:nWorker]
    primary_worker = findfirst(==(backend.primary_gpu), gpus)
    if batched
        schedule = rank_batch_schedule(nrank, parent.nCha, nWorker)
        ranks = fill(1:nrank, nWorker)
        ranks[1] = 1:maximum(schedule.shared)
    else
        schedule = haskey(backend.options, :schedule) ?
            rank_shared_schedule(nrank, parent.nCha, nWorker, backend.options.schedule; primary_worker) : nothing
        ranks = isnothing(schedule) ? rank_shared_ranges(nrank, nWorker; primary_worker) : schedule.ranks
    end
    nPoint, nGrid = parent.nSam*parent.nDyn, prod(parent.grid_size)
    # Scheduled paths select their coils separately.
    channels = isnothing(schedule) ?
        rank_shared_channel_ranges(parent.nCha, ranks, parent.nVox, nPoint, nGrid; primary_worker) : fill(1:0, nWorker)
    batch = min(nPoint, backend.sample_batch_size)
    # Fused pad/crop operates directly on the oversampled plan buffer.
    workspace_grid = isempty(backend.options) ? nGrid : 0
    workspace_batch = batched ? 0 : batch
    rows = 1:batch
    nodes = reshape(parent.nfft_traj, size(parent.nfft_traj, 1), nPoint)
    dims = lowrank_nfft_dims(parent.grid_size)
    workers = DistributedGPUWorker[]
    shards_any = Vector{Any}(undef, nWorker)
    warn_if_insufficient_gpu_worker_threads(nWorker; operation=:rank_shared_operator)
    pipeline = nothing
    staged = nothing
    try
        for gpu in gpus
            push!(workers, DistributedGPUWorker(gpu))
        end
        if !isnothing(pending)
            # The audited factors are ready. Let the workers upload their own
            # columns while the remaining point tables and FFT plans finish.
            if !istaskdone(pending) && rank_batch_upload_fits(parent, gpus, ranks, schedule)
                staged = Vector{Any}(undef, nWorker)
                run_on_workers!(staged, workers; phase=:rank_batch_upload) do i
                    stage_rank_batch(parent, ranks[i], schedule, i)
                end
            end
            grids = fetch(pending)
        end
        # Take ownership only once worker startup has succeeded. Lazy setup
        # allocates its own window alongside the factor uploads.
        if grids isa RankBatchPlans
            pipeline = grids.pipeline
            grids.pipeline = nothing
        end
        preparation = if !isnothing(schedule) && isnothing(pipeline)
            Threads.@spawn CUDA.device!(backend.primary_gpu) do
                batched ? RankBatchPipeline(nWorker, parent.nVox, nPoint) :
                    RankSharedPipeline(schedule, parent.nVox, nPoint)
            end
        end
        try
            run_on_workers!(shards_any, workers; phase=:rank_shared_setup) do i
                with_worker_buffers() do own
                    plan = nothing
                    try
                        # Upload on a separate stream. Join even if planning fails,
                        # then transfer ownership before another allocation can fail.
                        upload = isnothing(schedule) || !isnothing(staged) ? nothing : Threads.@spawn CUDA.device!(gpus[i]) do
                            factors = rank_worker_factors(parent, ranks[i])
                            try
                                CUDA.synchronize()
                            catch
                                foreach(release_projection_storage!, factors)
                                rethrow()
                            end
                            factors
                        end
                        local workspace, mask_local
                        try
                            plan = isnothing(grids) ? rank_worker_plan(@view(nodes[:, rows]), dims, batched) : nothing
                            workspace = MultiGPUHighOrderNormalWorkspace{T}(
                                own(CUDA.zeros(Complex{T}, workspace_grid)), own(CUDA.zeros(Complex{T}, workspace_grid)),
                                (own(CuVector{Complex{T}}(undef, workspace_batch)) for _ in 1:3)...,
                                own(CuVector{Complex{T}}(undef, parent.nVox)),
                                own(CUDA.zeros(Complex{T}, parent.nVox)))
                            mask_local = own(isnothing(grids) ? CuArray(parent.mask_idx) : CuVector{Int32}(undef, 0))
                        finally
                            if !isnothing(upload)
                                wait(upload; throw=false)
                                istaskfailed(upload) || foreach(own, fetch(upload))
                            end
                        end
                        if isnothing(staged)
                            q, basis = isnothing(upload) ? map(own, rank_worker_factors(parent, ranks[i])) : fetch(upload)
                            csm = own(batched ? rank_batch_csm(parent.csm, schedule, i) : CuArray(@view(parent.csm[:, channels[i]])))
                        else
                            # The outer cleanup owns this slot until the shard is returned.
                            (; q, basis, csm) = staged[i]
                        end
                        coil = own(CuVector{Complex{T}}(undef, batched ? 0 : parent.nVox))
                        weights2 = own(CuVector{T}(undef, batch))
                        sqrt_weights = own(CuVector{Complex{T}}(undef, isnothing(schedule) ? batch : 0))
                        execution = if batched
                            isnothing(grids) ? highorder_batched_workspace(plan, q, basis, csm, weights2,
                                mask_local, dims, 4; options=backend.options) :
                                bind_highorder_batched_workspace(grids[i], q, basis, csm, weights2)
                        elseif !isnothing(grids)
                            grids[i]
                        elseif !isempty(backend.options)
                            rank_pruned_workspace(plan, mask_local, backend.options)
                        end
                        P = isnothing(plan) ? AbstractNFFTPlan{T} : typeof(plan)
                        shard = RankSharedShard{T,P,typeof(basis),typeof(execution)}(gpus[i], ranks[i], channels[i], q, basis,
                            csm, coil, mask_local, weights2, sqrt_weights, batched ? nothing : plan,
                            parent.grid_size, rows, workspace, execution, false)
                        isnothing(grids) || (grids[i] = nothing)
                        shard
                    finally
                        batched && !isnothing(plan) && release_rank_batch_plan!(plan)
                    end
                end
            end
        catch
            # A simultaneous pinned allocation failure must not hide the worker error.
            if !isnothing(preparation)
                wait(preparation; throw=false)
                istaskfailed(preparation) || (pipeline = fetch(preparation))
            end
            rethrow()
        end
        isnothing(preparation) || (pipeline = fetch(preparation))
        if !isnothing(pipeline)
            run_on_workers!(pipeline.workers, workers; phase=:rank_pipeline_setup) do i
                shard = shards_any[i]
                # Batched kernels use Q in ADC order. The single-coil path
                # permutes its columns to match the sorted point table.
                batched || prepare_rank_fusion!(shard.execution, shard.q, shard.workspace)
                # The fixed point table and the reshaped FFT buffer now own
                # everything used by the scheduled path.
                shard.nfftplan = nothing
                with_worker_buffers() do own
                    worker = batched ? rank_batch_worker(shard, nWorker-1, i == 1, own) :
                        rank_coil_worker(shard, length(pipeline.partial[i]), own)
                    # The upload stream uses raw pointers to these stream-ordered allocations.
                    CUDA.synchronize()
                    if !isempty(shard.mask_idx)
                        empty_mask = CuVector{Int32}(undef, 0)
                        CUDA.unsafe_free!(shard.mask_idx)
                        shard.mask_idx = empty_mask
                    end
                    worker
                end
            end
        end
        S = typeof(first(shards_any))
        shards = Vector{S}(shards_any)
        CUDA.device!(backend.primary_gpu)
        return with_worker_buffers() do own
            # The masked input has reached the host before we collect the output.
            primary_input = own(CuVector{Complex{T}}(undef, parent.nVox))
            primary_sum = isnothing(schedule) ? own(similar(primary_input)) : primary_input
            host_image(i) = batched ? pipeline.images[i] : Vector{Complex{T}}(undef, parent.nVox)
            state = RankSharedState(schedule, pipeline, workers, shards, backend.primary_gpu, parent.nVox, nGrid, nPoint,
                parent.nCha, batch, nodes, isnothing(schedule) ? ones(T, nPoint) : T[], parent.csm, parent.mask_idx,
                own(CuArray(parent.mask_idx)), primary_input, primary_sum, host_image(1),
                Vector{Complex{T}}(undef, isnothing(schedule) ? parent.nVox : 0),
                Vector{Complex{T}}(undef, isnothing(schedule) ? batch : 0),
                [Vector{Complex{T}}(undef, isnothing(schedule) ? batch : 0) for _ in 1:nWorker],
                [host_image(i+1) for i in 1:nWorker],
                Vector{Nothing}(undef, nWorker), false)
            product = (y, x) -> rank_shared_normal!(y, state, x)
            empty_vector = CuVector{Complex{T}}(undef, 0)
            backend.verbose && @info "Rank-sharded shared operator ready" gpus primary_gpu=backend.primary_gpu ranks channels batch nPoint nVox=parent.nVox
            RankSharedNormalOp(nGrid, nGrid, false, true, product, nothing, nothing,
                0, 0, 0, empty_vector, empty_vector, state)
        end
    catch
        if !isempty(workers)
            done = Vector{Nothing}(undef, length(workers))
            try
                run_on_workers!(done, workers; phase=:rank_shared_setup_cleanup) do i
                    if isassigned(shards_any, i)
                        release_rank_shared_worker!(shards_any[i], pipeline, i)
                    else
                        CUDA.device_synchronize(; blocking=true)
                        # A completed shard owns its upload. Only unclaimed
                        # slots need cleanup if planning or binding failed.
                        if !isnothing(staged) && isassigned(staged, i)
                            foreach(release_projection_storage!, staged[i])
                        end
                    end
                    nothing
                end
            catch cleanup_error
                @warn "Failed to release incomplete rank workers" exception=(cleanup_error, catch_backtrace())
            end
            try
                shutdown_distributed_workers!(workers)
            catch err
                @warn "Failed to stop rank workers during setup" exception=(err, catch_backtrace())
            end
            try
                isnothing(pipeline) || close(pipeline)
            catch err
                @warn "Failed to release the rank pipeline during setup" exception=(err, catch_backtrace())
            end
            GC.gc(false)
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
        # A masked solve may switch streams between calls. Finish reading
        # the pinned sum before the workers reuse it on the next product.
        if state isa RankSharedState && state.pipeline isa RankBatchPipeline && output isa CUDA.AnyCuArray
            CUDA.synchronize()
        end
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
