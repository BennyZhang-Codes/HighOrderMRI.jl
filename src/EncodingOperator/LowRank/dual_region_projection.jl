struct DualRegionProjectionBudgetError <: Exception
    message::String
end

Base.showerror(io::IO, error::DualRegionProjectionBudgetError) = print(io, error.message)

"""Partition voxel ordinals into contiguous shards aligned to 32-site scale blocks."""
function _dual_region_voxel_shards(nv::Int, workers::Int)
    nv > 0 && workers > 0 || throw(ArgumentError("projection requires voxels and workers"))
    blocks = cld(nv, 32)
    count = min(workers, blocks)
    return [(32fld((i-1)*blocks, count)+1):min(32fld(i*blocks, count), nv) for i in 1:count]
end

function _dual_region_projection_host(a)
    if a isa CuArray
        return CUDA.device!(CUDA.device(a)) do
            Array(a)
        end
    end
    return Array(a)
end

function _dual_region_projection_input(P, ids)
    if P isa CuArray
        return CUDA.device!(CUDA.device(P)) do
            Array(@view P[ids, :])
        end
    end
    return Matrix(@view P[ids, :])
end

function _dual_region_projection_storage_bytes(nv, rank, storage)
    bytes = storage === :dense ? 8BigInt(nv)*rank :
        6BigInt(nv)*rank+4BigInt(cld(nv, 32))*rank
    return Int(min(bytes, typemax(Int)))
end

function _dual_region_projection_free_storage!(S)
    if S isa CuArray
        CUDA.device!(CUDA.device(S)) do
            CUDA.unsafe_free!(S)
        end
    elseif hasproperty(S, :payload) && hasproperty(S, :scales)
        if S.payload isa CuArray
            CUDA.device!(CUDA.device(S.payload)) do
                CUDA.unsafe_free!(S.payload)
                CUDA.unsafe_free!(S.scales)
            end
        end
    end
    return nothing
end

function _dual_region_full_shard_bytes(shards, nf, rank, input_element_bytes, input_on_primary)
    # A worker retains its local packed factor and, unless it can view P in
    # place, its own copy of the spatial features. Remote results cross the
    # host once and remain pinned until the primary has assembled them.
    device = BigInt[]
    host = BigInt(0)
    for (i, shard) in enumerate(shards)
        packed = _dual_region_projection_storage_bytes(length(shard), rank, :packed24)
        features = i == 1 && input_on_primary ? 0 : BigInt(length(shard))*nf*input_element_bytes
        push!(device, packed+features)
        host += features+(i == 1 ? 0 : packed)
    end
    return (; device, host)
end

function _dual_region_projection_plan(nv, nf, ncal, rank, gpus;
    storage, chunk_size, memory_budget_bytes, memory_fraction,
    primary_memory_bytes, device_memory_bytes, assembly, input_element_bytes=8, input_on_primary=false,
)
    storage in (:dense, :packed24) || throw(ArgumentError("projection storage must be :dense or :packed24"))
    assembly in (:auto, :host, :primary) || throw(ArgumentError("projection assembly must be :auto, :host or :primary"))
    chunk_size > 0 && memory_budget_bytes > 0 || throw(ArgumentError("projection memory and chunk budgets must be positive"))
    isfinite(memory_fraction) && 0 < memory_fraction <= 1 || throw(ArgumentError("projection memory_fraction must lie in (0,1]"))
    for bound in (primary_memory_bytes, device_memory_bytes)
        isnothing(bound) || (bound isa Integer && bound >= 0) ||
            throw(ArgumentError("projection device byte limits must be nothing or nonnegative integers"))
    end
    isempty(gpus) || all(gpu -> gpu < length(CUDA.devices()), gpus) ||
        throw(ArgumentError("projection GPU ID is unavailable"))
    assembly === :primary && isempty(gpus) && throw(ArgumentError("primary assembly requires a GPU"))
    output_bytes = _dual_region_projection_storage_bytes(nv, rank, storage)
    input_bytes = 8BigInt(ncal)*nf+16BigInt(ncal)*rank
    # Workspace: FP64 spatial tile and phase angles, ComplexF64 physical phase
    # and product, ComplexF32 deployed tile, plus encoded output and host staging.
    row_bytes = 24ncal+24rank+16nf+(storage === :packed24 ? 7rank : 0)
    host_row_bytes = 16nf+(storage === :dense ? 16rank : 14rank)
    shards = _dual_region_voxel_shards(nv, max(length(gpus), 1))
    active_gpus = isempty(gpus) ? Int[] : gpus[1:length(shards)]
    available = [CUDA.device!(gpu) do
        Int(min(CUDA.free_memory(), typemax(Int)))
    end for gpu in active_gpus]
    budgets = [min(floor(Int, memory_fraction*free),
        isnothing(device_memory_bytes) ? typemax(Int) : device_memory_bytes) for free in available]
    primary_budget = isempty(budgets) ? 0 : min(first(budgets),
        isnothing(primary_memory_bytes) ? typemax(Int) : primary_memory_bytes)
    minimum_scratch = input_bytes+32BigInt(row_bytes)
    primary_fits = !isempty(gpus) && output_bytes+minimum_scratch <= primary_budget
    assembly === :primary && !primary_fits && throw(DualRegionProjectionBudgetError("primary GPU cannot hold projected factor, calibration inputs and minimum scratch within its byte budget"))
    actual_assembly = assembly !== :host && primary_fits ? :primary_gpu : :host_tiled
    # Reserve a snapshot plus conversion/CPU-workspace ownership. This also
    # covers the transient FP32 host copy when calibration is widened to FP64.
    # GPU workers own their device copies under the separate device budget.
    host_fixed = 2input_bytes+(actual_assembly === :host_tiled ? output_bytes : 0)
    host_fixed < memory_budget_bytes || throw(DualRegionProjectionBudgetError("projection factor and calibration inputs exceed the host byte budget"))
    host_tile_limit = fld(max(0, memory_budget_bytes-Int(host_fixed)), max(1, length(shards)*host_row_bytes))
    chunk = min(max(32, chunk_size), max(nv, 32), host_tile_limit)
    if isempty(active_gpus)
        cpu_tile_limit = fld(max(0, memory_budget_bytes-Int(host_fixed)), row_bytes+host_row_bytes)
        chunk = min(chunk, cpu_tile_limit)
    else
        for (i, budget) in enumerate(budgets)
            fixed = input_bytes+(actual_assembly === :primary_gpu && i == 1 ? output_bytes : 0)
            effective_budget = actual_assembly === :primary_gpu && i == 1 ? min(budget, primary_budget) : budget
            tile_limit = fld(max(0, effective_budget-Int(min(fixed, typemax(Int)))), row_bytes)
            chunk = min(chunk, tile_limit)
        end
    end
    chunk = 32fld(chunk, 32)
    chunk >= 32 || throw(DualRegionProjectionBudgetError("projection byte budget cannot hold one aligned 32-voxel scratch tile per worker"))
    scratch = input_bytes+chunk*row_bytes
    primary_peak_estimate = isempty(gpus) ? 0 :
        (actual_assembly === :primary_gpu ? output_bytes : 0)+Int(scratch)
    host_peak_estimate = Int(host_fixed)+length(shards)*chunk*host_row_bytes+
        (isempty(active_gpus) ? chunk*row_bytes : 0)
    full_shards = false
    if storage === :packed24 && actual_assembly === :primary_gpu && length(active_gpus) > 1 && input_element_bytes > 0
        extra = _dual_region_full_shard_bytes(shards, nf, rank, input_element_bytes, input_on_primary)
        primary_full = primary_peak_estimate+first(extra.device)
        host_full = host_peak_estimate+extra.host
        full_shards = host_full <= memory_budget_bytes && primary_full <= primary_budget &&
            all(i -> scratch+extra.device[i] <= budgets[i], 2:length(budgets))
        if full_shards
            primary_peak_estimate = Int(primary_full)
            host_peak_estimate = Int(host_full)
        end
    end
    return (; storage, assembly=actual_assembly, full_shards, output_bytes, input_bytes=Int(input_bytes),
        row_bytes, host_row_bytes, chunk_size=chunk, shards, gpus=active_gpus,
        device_available_bytes=available, device_budget_bytes=budgets,
        primary_budget_bytes=primary_budget, host_budget_bytes=memory_budget_bytes,
        host_peak_estimate, primary_peak_estimate)
end

function _dual_region_projection_allocate(nv, rank, storage, arrayType)
    if storage === :dense
        return arrayType === CuArray ? CuArray{ComplexF32}(undef, nv, rank) : Matrix{ComplexF32}(undef, nv, rank)
    end
    return _packed_spatial_allocate(Float32, nv, rank, arrayType)
end

function _dual_region_projection_write!(target, tile, first_voxel, storage, primary_gpu, assembly_lock)
    function write_tile()
        if storage === :dense
            ids = first_voxel:first_voxel+size(tile, 1)-1
            copyto!(@view(target[ids, :]), tile)
        else
            _packed_spatial_copy_tile!(target, tile, first_voxel)
        end
        return nothing
    end
    if isnothing(primary_gpu)
        write_tile()
    else
        lock(assembly_lock) do
            CUDA.device!(primary_gpu) do
                write_tile()
                # Host staging belongs to a worker and is reused immediately.
                # Complete its H2D copy before allowing that worker to proceed.
                CUDA.synchronize()
            end
        end
    end
    return nothing
end

function _dual_region_projection_worker!(target, P, Acal, co, shard, gpu, plan,
    assembly_lock, worker_hook, check_budget, reuse_dense_workspace,
)
    function project_shard()
        prototype = isnothing(gpu) ? Matrix{Float64}(undef, 0, size(P, 2)) :
            CuArray{Float64}(undef, 0, size(P, 2))
        workspace = nothing
        local_packed = nothing
        try
            isnothing(check_budget) || check_budget()
            workspace = _dual_region_projection_workspace(prototype, Acal, co, plan.chunk_size)
            isnothing(worker_hook) || worker_hook(gpu, shard)
            primary_gpu = plan.assembly === :primary_gpu ? first(plan.gpus) : nothing
            direct_primary = !isnothing(gpu) && gpu == primary_gpu
            reuse_host_input = reuse_dense_workspace && plan.storage === :dense && !(P isa CuArray)
            use_host_staging = reuse_host_input && !isnothing(gpu)
            host_features = use_host_staging ? Matrix{Float64}(undef, plan.chunk_size, size(P, 2)) : nothing
            host_tile = use_host_staging && !direct_primary ?
                Matrix{ComplexF32}(undef, plan.chunk_size, size(co, 2)) : nothing
            for start_voxel in first(shard):plan.chunk_size:last(shard)
                isnothing(check_budget) || check_budget()
                ids = start_voxel:min(start_voxel+plan.chunk_size-1, last(shard))
                same_input_device = !isnothing(gpu) && P isa CuArray && CUDA.device(P) == CUDA.device()
                input = same_input_device || reuse_host_input ?
                    view(P, ids, :) : _dual_region_projection_input(P, ids)
                tile = _dual_region_project_tile!(workspace, input; host_features)
                if plan.storage === :dense
                    transfer_tile = if !isnothing(host_tile)
                        _dual_region_copy_projection_rows!(host_tile, workspace.tile, length(ids))
                        view(host_tile, 1:length(ids), :)
                    elseif direct_primary || (reuse_dense_workspace && isnothing(gpu))
                        tile
                    else
                        Array(tile)
                    end
                    _dual_region_projection_write!(target, transfer_tile, start_voxel, :dense, primary_gpu, assembly_lock)
                elseif direct_primary
                    # Submit writes to the shared target under the same lock as remote copies.
                    lock(assembly_lock) do
                        _packed_spatial_encode_tile!(target, tile, start_voxel)
                    end
                else
                    local_packed = _packed_spatial_allocate(Float32, length(ids), size(co, 2),
                        isnothing(gpu) ? Array : CuArray)
                    _packed_spatial_encode_tile!(local_packed, tile, 1)
                    transfer_packed = _packed_spatial_to_backend(local_packed, Array)
                    _dual_region_projection_write!(target, transfer_packed, start_voxel, :packed24, primary_gpu, assembly_lock)
                    _dual_region_projection_free_storage!(local_packed)
                    local_packed = nothing
                end
            end
            isnothing(check_budget) || check_budget()
        finally
            try
                isnothing(gpu) || CUDA.synchronize()
            finally
                isnothing(local_packed) || _dual_region_projection_free_storage!(local_packed)
                isnothing(workspace) || _dual_region_projection_release!(workspace)
                prototype isa CuArray && CUDA.unsafe_free!(prototype)
            end
        end
        return nothing
    end
    if isnothing(gpu)
        project_shard()
    else
        # CUDA's active device belongs to each task. Establish and restore it
        # explicitly for every worker, including a task that throws.
        CUDA.device!(gpu) do
            project_shard()
        end
    end
    return nothing
end

function _dual_region_pinned_array!(buffers, ::Type{T}, dims::Int...) where T
    bytes = Base.checked_mul(prod(dims), sizeof(T))
    buffer = CUDA.alloc(CUDA.HostMemory, bytes, CUDA.MEMHOSTALLOC_PORTABLE)
    push!(buffers, buffer)
    return unsafe_wrap(Array, Ptr{T}(pointer(buffer)), dims; own=false)
end

# These raw host allocations have no finalizer. Try every release even if
# the driver reports an earlier asynchronous error on one of them.
function free_pinned_buffers!(buffers)
    failures = CompositeException()
    for buffer in buffers
        try
            CUDA.free(buffer)
        catch err
            push!(failures, err)
        end
    end
    empty!(buffers)
    isempty(failures) || throw(failures)
    return nothing
end

function _dual_region_project_full_shard!(part, host_input, P, Acal, co, shard, gpu, plan, worker_hook, check_budget)
    CUDA.device!(gpu) do
        remote_input = scratch = local_S = nothing
        try
            isnothing(check_budget) || check_budget()
            if isnothing(host_input)
                input = view(P, shard, :)
            else
                remote_input = CuArray(host_input)
                input = remote_input
            end
            local_S = part.payload isa CuArray ? part :
                _packed_spatial_allocate(Float32, length(shard), size(co, 2), CuArray)
            scratch = _dual_region_projection_workspace(input, Acal, co, plan.chunk_size)
            isnothing(worker_hook) || worker_hook(gpu, shard)
            for lo in 1:plan.chunk_size:length(shard)
                isnothing(check_budget) || check_budget()
                rows = lo:min(lo+plan.chunk_size-1, length(shard))
                tile = _dual_region_project_tile!(scratch, view(input, rows, :))
                _packed_spatial_encode_tile!(local_S, tile, lo)
            end
            if part !== local_S
                copyto!(part.payload, local_S.payload)
                copyto!(part.scales, local_S.scales)
            end
        finally
            try
                CUDA.synchronize()
            finally
                isnothing(local_S) || local_S === part || _dual_region_projection_free_storage!(local_S)
                isnothing(scratch) || _dual_region_projection_release!(scratch)
                isnothing(remote_input) || CUDA.unsafe_free!(remote_input)
            end
        end
    end
    return nothing
end

function _dual_region_project_full_shards!(target, P, calibrations, coefficients, plan, worker_hook, check_budget)
    return CUDA.device!(first(plan.gpus)) do
        parts = PackedSpatialBasis[]
        inputs = Union{Nothing,Matrix{eltype(P)}}[]
        buffers = CUDA.HostMemory[]
        rank = size(target, 2)
        try
            push!(parts, _packed_spatial_allocate(Float32, length(first(plan.shards)), rank, CuArray))
            # Reserve all pinned storage before launching any worker. OS pinning limits
            # can be tighter than the requested host budget; in that case use tiles.
            try
                for (i, shard) in enumerate(plan.shards)
                    isnothing(check_budget) || check_budget()
                    n = length(shard)
                    resident = P isa CuArray && CUDA.device(P) == CUDA.CuDevice(plan.gpus[i])
                    push!(inputs, resident ? nothing : _dual_region_pinned_array!(buffers, eltype(P), n, size(P, 2)))
                    if i > 1
                        payload = _dual_region_pinned_array!(buffers, UInt8, 6n*rank)
                        scales = _dual_region_pinned_array!(buffers, Float32, cld(n, 32), rank)
                        push!(parts, PackedSpatialBasis{Float32}(payload, scales, n, rank))
                    end
                end
            catch err
                if err isa CUDA.OutOfGPUMemoryError || (err isa CUDA.CuError && err.code == CUDA.ERROR_OUT_OF_MEMORY)
                    return false
                end
                rethrow()
            end
            for (shard, input) in zip(plan.shards, inputs)
                isnothing(check_budget) || check_budget()
                isnothing(input) && continue
                if P isa CuArray
                    # Copy contiguous feature columns before the source GPU starts projecting.
                    CUDA.device!(CUDA.device(P)) do
                        for j in axes(P, 2)
                            copyto!(input, (j-1)*length(shard)+1, P,
                                (j-1)*size(P, 1)+first(shard), length(shard))
                        end
                    end
                else
                    copyto!(input, view(P, shard, :))
                end
            end
            # Every writer owns its shard. Join all tasks before merging or releasing it.
            @sync for i in eachindex(parts)
                Threads.@spawn _dual_region_project_full_shard!(parts[i], inputs[i], P, calibrations[i],
                    coefficients[i], plan.shards[i], plan.gpus[i], plan, worker_hook, check_budget)
            end
            for (shard, part) in zip(plan.shards, parts)
                _packed_spatial_copy_tile!(target, part, first(shard))
            end
        finally
            try
                CUDA.synchronize()
            finally
                isempty(parts) || _dual_region_projection_free_storage!(first(parts))
                free_pinned_buffers!(buffers)
            end
        end
        return true
    end
end

"""
    _dual_region_parallel_spatial(gpus; storage=:dense, kwargs...)

Create a spatial deployment callable for the dual-region builder. Voxel
shards and scratch tiles align to 32-site packed scale blocks. `assembly=:auto`
keeps the assembled factor on the first requested GPU when its output, scales,
calibration inputs and bounded scratch fit that device's free-memory allowance;
otherwise it writes bounded tiles into a full host factor. With sufficient host
and device memory, packed multi-GPU workers accumulate independent shards and
return remote shards through pinned host memory for final assembly. No full host factor
is allocated for primary-GPU assembly. An empty GPU list uses the CPU.
"""
function _dual_region_parallel_spatial(gpus::AbstractVector{<:Integer}; kwargs...)
    ids = Int.(collect(gpus))
    return (P, Acal, co; chunk_size, memory_budget_bytes) ->
        _dual_region_parallel_spatial(P, Acal, co; gpus=ids, chunk_size, memory_budget_bytes, kwargs...)
end

function _dual_region_parallel_spatial(P, Acal, co;
    gpus::AbstractVector{<:Integer}=Int[], storage::Symbol=:dense,
    chunk_size::Int=4096, memory_budget_bytes::Int=typemax(Int),
    memory_fraction::Real=0.7, primary_memory_bytes=nothing,
    device_memory_bytes=nothing, assembly::Symbol=:auto, worker_hook=nothing,
    check_budget=nothing, reuse_dense_workspace::Bool=false, pipeline_packed::Bool=false,
)
    size(P, 2) == size(Acal, 2) && size(Acal, 1) == size(co, 1) ||
        throw(DimensionMismatch("spatial projection feature/calibration dimensions"))
    size(P, 1) > 0 && size(co, 2) > 0 || throw(ArgumentError("spatial projection requires voxels and rank"))
    ids = Int.(collect(gpus))
    allunique(ids) && all(>=(0), ids) ||
        throw(ArgumentError("projection GPU IDs must be distinct and nonnegative"))
    isempty(ids) || CUDA.functional() || throw(ArgumentError("CUDA projection requires a functional device"))
    cuda_used = !isempty(ids) || P isa CuArray || Acal isa CuArray || co isa CuArray
    caller_device = cuda_used ? CUDA.device() : nothing
    target = nothing
    completed = false
    try
        isnothing(check_budget) || check_budget()
        on_device(a, gpu) = a isa CuArray && CUDA.device(a) == CUDA.CuDevice(gpu)
        plan = _dual_region_projection_plan(size(P, 1), size(P, 2), size(Acal, 1), size(co, 2), ids;
            storage, chunk_size, memory_budget_bytes, memory_fraction,
            primary_memory_bytes, device_memory_bytes, assembly,
            input_element_bytes=isbitstype(eltype(P)) ? sizeof(eltype(P)) : 0,
            input_on_primary=!isempty(ids) && on_device(P, first(ids)))
        needs_host(a) = isempty(plan.gpus) || any(gpu -> !on_device(a, gpu), plan.gpus)
        host_Acal = needs_host(Acal) ? convert(Matrix{Float64}, _dual_region_projection_host(Acal)) : nothing
        host_co = needs_host(co) ? convert(Matrix{ComplexF64}, _dual_region_projection_host(co)) : nothing
        primary_gpu = plan.assembly === :primary_gpu ? first(plan.gpus) : nothing
        target = isnothing(primary_gpu) ? _dual_region_projection_allocate(size(P, 1), size(co, 2), storage, Array) :
            CUDA.device!(primary_gpu) do
                _dual_region_projection_allocate(size(P, 1), size(co, 2), storage, CuArray)
            end
        assembly_lock = ReentrantLock()
        full_shards = false
        if isempty(plan.gpus)
            _dual_region_projection_worker!(target, P, host_Acal, host_co, only(plan.shards), nothing,
                plan, assembly_lock, worker_hook, check_budget, reuse_dense_workspace)
        elseif plan.full_shards
            calibrations = [on_device(Acal, gpu) ? Acal : host_Acal for gpu in plan.gpus]
            coefficients = [on_device(co, gpu) ? co : host_co for gpu in plan.gpus]
            full_shards = _dual_region_project_full_shards!(target, P, calibrations, coefficients, plan, worker_hook, check_budget)
        end
        segments = pipeline_packed && !isnothing(host_Acal) && !isnothing(host_co) ?
            _weighted_cur_segment_plan(plan, P, size(co, 2)) : nothing
        staged = !isnothing(segments) && _weighted_cur_segments!(target, P, host_Acal, host_co,
            segments, worker_hook, check_budget)
        allocation = staged ? segments : plan
        if !isempty(plan.gpus) && !full_shards && !staged
            # @sync waits for every worker even when one fails, before the
            # coordinator releases the shared target or restores its device.
            @sync for (gpu, shard) in zip(plan.gpus, plan.shards)
                let worker_Acal=on_device(Acal, gpu) ? Acal : host_Acal,
                    worker_co=on_device(co, gpu) ? co : host_co,
                    worker_gpu=gpu, worker_shard=shard
                    Threads.@spawn _dual_region_projection_worker!(target, P, worker_Acal, worker_co,
                        worker_shard, worker_gpu, plan, assembly_lock, worker_hook, check_budget,
                        reuse_dense_workspace)
                end
            end
        end
        function spatial_block(sites)
            read_block() = storage === :dense ? Array(target[sites, :]) :
                Array(_packed_spatial_block(target, sites))
            return isnothing(primary_gpu) ? read_block() : CUDA.device!(read_block, primary_gpu)
        end
        completed = true
        return (; S=target, spatial_block, diagnostics=(;
            storage, element_type=:ComplexF32, projection_backend=isempty(plan.gpus) ? :cpu : :cuda,
            assembly=staged ? :host_segments : plan.assembly, full_shards, residency=isnothing(primary_gpu) ? :host : :gpu,
            primary_gpu, gpus=plan.gpus, shard_ranges=plan.shards,
            bytes=plan.output_bytes, scratch_rows=plan.chunk_size,
            device_available_bytes=plan.device_available_bytes,
            device_budget_bytes=plan.device_budget_bytes,
            primary_budget_bytes=plan.primary_budget_bytes,
            host_peak_estimate=allocation.host_peak_estimate,
            primary_peak_estimate=allocation.primary_peak_estimate,
            full_host_factor=plan.assembly === :host_tiled,
            worker_count=length(plan.shards)))
    finally
        if !completed && !isnothing(target)
            if hasproperty(target, :payload)
                target.payload isa CuArray ? CUDA.device!(CUDA.device(target.payload)) do
                    _dual_region_projection_free_storage!(target)
                end : _dual_region_projection_free_storage!(target)
            elseif target isa CuArray
                CUDA.device!(CUDA.device(target)) do
                    _dual_region_projection_free_storage!(target)
                end
            end
        end
        isnothing(caller_device) || CUDA.device!(caller_device)
    end
end
