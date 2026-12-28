# Host assembly writes disjoint row ranges of Q or S. For primary-GPU
# assembly, remote workers copy their packed shards to pinned host buffers.
function project_full_shard!(part, host_input, P, Acal, co, shard, gpu, plan, worker_hook, check_budget)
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
            local_S = part isa PackedSpatialBasis && part.payload isa CuArray ? part :
                allocate_projection_storage(length(shard), size(co, 2), plan.storage, CuArray)
            scratch = projection_workspace(input, Acal, co, plan.chunk_size)
            isnothing(worker_hook) || worker_hook(gpu, shard)
            for lo in 1:plan.chunk_size:length(shard)
                isnothing(check_budget) || check_budget()
                rows = lo:min(lo+plan.chunk_size-1, length(shard))
                tile = project_tile!(scratch, view(input, rows, :))
                if plan.storage === :dense
                    @views local_S[rows, :] .= tile
                else
                    _packed_spatial_encode_tile!(local_S, tile, lo)
                end
            end
            if plan.storage === :dense
                copy_projection_rows!(part, local_S, length(shard), first(shard))
            elseif plan.assembly === :host_shards
                _packed_spatial_copy_tile!(part, local_S, first(shard))
            elseif part !== local_S
                copyto!(part.payload, local_S.payload)
                copyto!(part.scales, local_S.scales)
            end
        finally
            # Finish writes before releasing the worker's storage. The
            # coordinator retains the destination, including on failure.
            try
                CUDA.synchronize()
            finally
                isnothing(local_S) || local_S === part || release_projection_storage!(local_S)
                isnothing(scratch) || release_projection_workspace!(scratch)
                isnothing(remote_input) || CUDA.unsafe_free!(remote_input)
            end
        end
    end
    return nothing
end

function project_full_shards!(target, P, calibrations, coefficients, plan, worker_hook, check_budget)
    return CUDA.device!(first(plan.gpus)) do
        parts = PackedSpatialBasis[]
        inputs = Union{Nothing,Matrix{eltype(P)}}[]
        buffers = CUDA.HostMemory[]
        rank = size(target, 2)
        try
            push!(parts, _packed_spatial_allocate(Float32, length(first(plan.shards)), rank, CuArray))
            # Allocate all pinned buffers before launching workers so we can
            # fall back to tiles if the OS pinning limit is too low.
            try
                for (i, shard) in enumerate(plan.shards)
                    isnothing(check_budget) || check_budget()
                    n = length(shard)
                    resident = P isa CuArray && CUDA.device(P) == CUDA.CuDevice(plan.gpus[i])
                    push!(inputs, resident ? nothing : allocate_pinned_array!(buffers, eltype(P), n, size(P, 2)))
                    if i > 1
                        payload = allocate_pinned_array!(buffers, UInt8, 6n*rank)
                        scales = allocate_pinned_array!(buffers, Float32, cld(n, 32), rank)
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
            # Each worker synchronizes its stream before returning. Join all
            # workers before merging the shards or freeing them on error.
            @sync for i in eachindex(parts)
                Threads.@spawn project_full_shard!(parts[i], inputs[i], P, calibrations[i],
                    coefficients[i], plan.shards[i], plan.gpus[i], plan, worker_hook, check_budget)
            end
            for (shard, part) in zip(plan.shards, parts)
                _packed_spatial_copy_tile!(target, part, first(shard))
            end
        finally
            # The primary stream may still be reading the first GPU shard
            # and the pinned host copies of the other shards.
            try
                CUDA.synchronize()
            finally
                try
                    isempty(parts) || release_projection_storage!(first(parts))
                finally
                    free_pinned_buffers!(buffers)
                end
            end
        end
        return true
    end
end

"""
    _weighted_cur_shard_plan(plan, P, rank)

Check each GPU for its feature rows and rounded Q or packed S shard in
addition to the tile workspace. Concurrent uploads can hold a host copy
of every feature row. Return `nothing` to keep the bounded transfer path.
"""
function _weighted_cur_shard_plan(plan, P, rank)
    plan.assembly === :host_tiled && length(plan.gpus) > 1 && P isa Matrix{Float32} || return nothing
    host = big(plan.host_peak_estimate) + sizeof(P)
    host <= plan.host_budget_bytes || return nothing
    primary = 0
    for (i, shard) in enumerate(plan.shards)
        n = length(shard)
        device = plan.primary_peak_estimate + big(n)*size(P, 2)*sizeof(eltype(P)) +
            projection_storage_bytes(n, rank, plan.storage)
        device <= plan.device_budget_bytes[i] || return nothing
        if i == 1
            device <= plan.primary_budget_bytes || return nothing
            primary = Int(device)
        end
    end
    return merge(plan, (; assembly=:host_shards, host_peak_estimate=Int(host), primary_peak_estimate=primary))
end

# Stage several complete projection tiles per transfer. The last segment of
# each shard ends on a scale boundary except for the true global tail.
function _weighted_cur_segment_plan(plan, P, rank)
    plan.storage === :packed24 && plan.assembly === :host_tiled &&
        P isa Matrix{Float32} && !isempty(plan.gpus) || return nothing
    chunk = plan.chunk_size
    rows = min(maximum(length, plan.shards), 256chunk)
    # Both slots, the host master and a resident feature shard must fit.
    slot_bytes = projection_storage_bytes(rows, rank, :packed24)
    host = plan.host_peak_estimate + 2BigInt(slot_bytes)*length(plan.gpus)
    device = plan.primary_peak_estimate + 2BigInt(slot_bytes) +
        BigInt(maximum(length, plan.shards))*sizeof(eltype(P))*size(P, 2)
    host <= plan.host_budget_bytes && device <= minimum(plan.device_budget_bytes) || return nothing
    return merge(plan, (; segment_rows=rows, host_peak_estimate=Int(host), primary_peak_estimate=Int(device)))
end

function _weighted_cur_segment_worker!(target, P, Acal, co, shard, gpu, plan, slots, worker_hook, check_budget)
    CUDA.device!(gpu) do
        down = CUDA.CuStream()
        device = PackedSpatialBasis[]
        features = scratch = nothing
        rank = size(co, 2)
        try
            isnothing(check_budget) || check_budget()
            features = CuMatrix{Float32}(undef, length(shard), size(P, 2))
            for j in axes(P, 2)
                copyto!(features, (j-1)*length(shard)+1, P, (j-1)*size(P, 1)+first(shard), length(shard))
            end
            scratch = projection_workspace(features, Acal, co, plan.chunk_size)
            isnothing(worker_hook) || worker_hook(gpu, shard)
            ready = CUDA.CuEvent()
            copied = (CUDA.CuEvent(), CUDA.CuEvent())
            for (step, lo) in enumerate(1:plan.segment_rows:length(shard))
                i = mod1(step, 2)
                stop = min(lo+plan.segment_rows-1, length(shard))
                n = stop-lo+1
                # A short final segment needs its own column stride. The previous
                # transfer for this slot was drained in the preceding iteration.
                if i > length(device) || size(device[i], 1) != n
                    i <= length(device) && _packed_spatial_release!(popat!(device, i))
                    insert!(device, i, _packed_spatial_allocate(Float32, n, rank, CuArray))
                end
                packed = device[i]
                for j in lo:plan.chunk_size:stop
                    isnothing(check_budget) || check_budget()
                    rows = j:min(j+plan.chunk_size-1, stop)
                    tile = project_tile!(scratch, view(features, rows, :))
                    _packed_spatial_encode_tile!(packed, tile, j-lo+1)
                end
                CUDA.record(ready, CUDA.stream())
                CUDA.wait(ready, down)
                for (dst, src) in ((slots[i].payload, packed.payload), (slots[i].scales, packed.scales))
                    unsafe_copyto!(pointer(dst), pointer(src), length(src); stream=down, async=true)
                end
                CUDA.record(copied[i], down)
                if step > 1
                    # Read the previous slot only after both its payload and
                    # scales have reached host memory. The next step reuses it.
                    prev = 3-i
                    CUDA.synchronize(copied[prev]; blocking=true)
                    _packed_spatial_copy_tile!(target, slots[prev], first(shard)+lo-plan.segment_rows-1)
                end
                if stop == length(shard)
                    CUDA.synchronize(copied[i]; blocking=true)
                    tail = PackedSpatialBasis{Float32}(view(slots[i].payload, 1:6n*rank),
                        reshape(view(slots[i].scales, 1:cld(n, 32)*rank), cld(n, 32), rank), n, rank)
                    _packed_spatial_copy_tile!(target, tail, first(shard)+lo-1)
                end
            end
            isnothing(check_budget) || check_budget()
        finally
            # An error can leave work on either stream. Wait for projection
            # and then for downloads before freeing the worker's GPU buffers.
            try
                CUDA.synchronize()
            finally
                try
                    CUDA.synchronize(down)
                finally
                    foreach(_packed_spatial_release!, device)
                    isnothing(scratch) || release_projection_workspace!(scratch)
                    isnothing(features) || CUDA.unsafe_free!(features)
                end
            end
        end
    end
    return nothing
end

function _weighted_cur_segments!(target, P, Acal, co, plan, worker_hook, check_budget)
    n, rank = plan.segment_rows, size(co, 2)
    buffers = CUDA.HostMemory[]
    function slot()
        data = allocate_pinned_array!(buffers, UInt8, 6n*rank)
        scales = allocate_pinned_array!(buffers, Float32, cld(n, 32), rank)
        return PackedSpatialBasis{Float32}(data, scales, n, rank)
    end
    try
        slots = try
            [(slot(), slot()) for _ in plan.gpus]
        catch err
            # Use the existing tiled path if the OS cannot pin the window.
            if err isa CUDA.OutOfGPUMemoryError || (err isa CUDA.CuError && err.code == CUDA.ERROR_OUT_OF_MEMORY)
                return false
            end
            rethrow()
        end
        @sync for i in eachindex(plan.gpus)
            Threads.@spawn _weighted_cur_segment_worker!(target, P, Acal, co, plan.shards[i],
                plan.gpus[i], plan, slots[i], worker_hook, check_budget)
        end
    finally
        # Each worker waits for its own transfers. Even on error, @sync
        # joins all workers before we free the pinned memory behind the slots.
        free_pinned_buffers!(buffers)
    end
    return true
end
