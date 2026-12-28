# A four-coil window limits the number of maps in flight. Each worker reuses
# its first coil and ADC buffers. All streams run on its persistent worker.
struct RankCoilSlot
    coil     :: CuVector{ComplexF32}
    adc      :: CuVector{ComplexF32}
    ready    :: CUDA.CuEvent
    produced :: CUDA.CuEvent
    copied   :: CUDA.CuEvent
    back     :: CUDA.CuEvent
    done     :: CUDA.CuEvent
end

struct RankCoilWorker
    slots :: Vector{RankCoilSlot}
    load  :: CUDA.CuStream
    down  :: CUDA.CuStream
    up    :: CUDA.CuStream
end

struct RankSharedPipeline
    workers :: Vector{RankCoilWorker}
    slot    :: Matrix{Int}
    buffers :: Vector{CUDA.HostMemory}
    coils   :: Vector{Vector{ComplexF32}}
    totals  :: Vector{Vector{ComplexF32}}
    partial :: Vector{Vector{Vector{ComplexF32}}}
end

function prepare_rank_fusion! end

function RankSharedPipeline(schedule, nv, nt)
    nworker, ncha = size(schedule.local_ranks)
    width = min(4, ncha)
    slots = zeros(Int, nworker, ncha)
    for i in 1:nworker, lo in 1:width:ncha
        slot = 0
        for c in lo:min(lo+width-1, ncha)
            isempty(schedule.local_ranks[i,c]) && continue
            slot += 1
            slots[i,c] = slot
        end
    end
    workers = Vector{RankCoilWorker}(undef, nworker)
    buffers = CUDA.HostMemory[]
    pinned(n) = allocate_pinned_array!(buffers, ComplexF32, n)
    try
        # Own all page-locked memory. The parent CSM and the caller's data
        # remain ordinary, reusable arrays and need no host registration.
        coils = [pinned(nv) for _ in 1:width]
        totals = [pinned(nt) for _ in 1:width]
        partial = [[pinned(nt) for _ in 1:maximum(row)] for row in eachrow(slots)]
        return RankSharedPipeline(workers, slots, buffers, coils, totals, partial)
    catch
        free_pinned_buffers!(buffers; setup_failed=true)
        rethrow()
    end
end

# Workers must finish all asynchronous copies before the pinned arrays are freed.
function Base.close(pipe::RankSharedPipeline)
    empty!(pipe.coils)
    empty!(pipe.totals)
    empty!(pipe.partial)
    empty!(pipe.workers)
    free_pinned_buffers!(pipe.buffers)
    return nothing
end

function rank_coil_worker(shard, count, own)
    slots = map(1:count) do j
        coil = j == 1 ? shard.coil : own(similar(shard.coil))
        adc = j == 1 ? shard.workspace.k_channel : own(similar(shard.workspace.k_channel))
        RankCoilSlot(coil, adc, CUDA.CuEvent(), CUDA.CuEvent(), CUDA.CuEvent(), CUDA.CuEvent(), CUDA.CuEvent())
    end
    return RankCoilWorker(slots, CUDA.CuStream(), CUDA.CuStream(), CUDA.CuStream())
end

"""
    release_rank_slots!(worker)

Release the extra coil and ADC buffers on the worker's device after
synchronization. Slot 1 borrows `shard.coil` and `shard.workspace.k_channel`.
The shard releases both arrays.
"""
function release_rank_slots!(worker::RankCoilWorker)
    failures = CompositeException()
    for slot in Iterators.drop(worker.slots, 1), buffer in (slot.coil, slot.adc)
        try
            CUDA.unsafe_free!(buffer)
        catch err
            push!(failures, err)
        end
    end
    empty!(worker.slots)
    isempty(failures) || throw(failures)
    return nothing
end

# Both arrays are owned by the pipeline until all workers have drained.
function rank_async_copy!(dst, src, stream)
    length(dst) == length(src) || throw(DimensionMismatch("rank pipeline transfer"))
    unsafe_copyto!(pointer(dst), pointer(src), length(src); stream, async=true)
    return nothing
end

function rank_stage_coil!(state, pipe, a, c, data)
    copyto!(pipe.coils[a], 1, state.csm_host, (c-1)*state.nVox+1, state.nVox)
    isnothing(data) || copyto!(pipe.totals[a], 1, data, (c-1)*state.nPoint+1, state.nPoint)
    return nothing
end

function rank_upload_coil!(worker, slot, pipe, a, rhs)
    rank_async_copy!(slot.coil, pipe.coils[a], worker.load)
    rhs && rank_async_copy!(slot.adc, pipe.totals[a], worker.load)
    CUDA.record(slot.ready, worker.load)
    return nothing
end

function rank_pipeline_window!(state, pipe, channels, data)
    rhs = !isnothing(data)
    initial = first(channels) == 1
    if initial
        for (a, c) in enumerate(channels)
            rank_stage_coil!(state, pipe, a, c, data)
        end
    elseif rhs
        return nothing
    end
    run_on_workers!(state.completed, state.workers; phase=:rank_upload) do i
        worker = pipe.workers[i]
        shard = state.shards[i]
        if initial
            for (a, c) in enumerate(channels)
                j = pipe.slot[i,c]
                iszero(j) && continue
                rank_upload_coil!(worker, worker.slots[j], pipe, a, rhs)
            end
        end
        if !rhs
            for c in channels
                j = pipe.slot[i,c]
                iszero(j) && continue
                slot = worker.slots[j]
                CUDA.wait(slot.ready, CUDA.stream())
                rank_shared_local_forward!(shard, shard.execution, state.schedule.local_ranks[i,c],
                    slot.coil, slot.adc)
                CUDA.record(slot.produced, CUDA.stream())
                CUDA.wait(slot.produced, worker.down)
                rank_async_copy!(pipe.partial[i][j], slot.adc, worker.down)
                CUDA.record(slot.copied, worker.down)
            end
        end
        nothing
    end
    return nothing
end

# Shared by forward, adjoint, weighted RHS and normal. Data are supplied
# only for adjoint/RHS. The normal must assemble a complete ADC prediction
# per coil before any partial adjoint, including when ranks are replicated.
function rank_pipeline_apply!(output, state, x, data; sqrt_weights=nothing, weighted_rhs=false, forward=false)
    state.released && error("rank-shared backend was released")
    try
        return rank_pipeline_product!(output, state, state.pipeline, x, data, sqrt_weights, weighted_rhs, forward)
    catch
        # A failed window can leave asynchronous transfers in flight. Drain them
        # before the caller retries with the same slot and pinned memory.
        try
            forward && output isa CUDA.AnyCuArray && CUDA.synchronize()
        finally
            run_on_workers!(state.completed, state.workers; phase=:rank_pipeline_drain) do _
                CUDA.device_synchronize(; blocking=true)
                nothing
            end
        end
        rethrow()
    end
end

function rank_pipeline_product!(output, state, pipe, x, data, sqrt_weights, weighted_rhs, forward)
    rhs = !isnothing(data)
    weighted = rhs ? weighted_rhs : !isempty(state.weights2)
    if !rhs
        shared_image_input!(state, x)
    end
    run_on_workers!(state.completed, state.workers; phase=:rank_input) do i
        shard = state.shards[i]
        rhs || copyto!(shard.workspace.x_input, state.host_input)
        forward || fill!(shard.workspace.x_output, 0)
        if !isnothing(sqrt_weights)
            isempty(shard.sqrt_weights) && (shard.sqrt_weights = similar(shard.workspace.k_channel))
            copyto!(shard.sqrt_weights, sqrt_weights)
        end
        nothing
    end
    width = length(pipe.coils)
    for lo in 1:width:state.nCha
        channels = lo:min(lo+width-1, state.nCha)
        rank_pipeline_window!(state, pipe, channels, data)
        for (a, c) in enumerate(channels)
            total = pipe.totals[a]
            next_coil = c + width
            if !rhs
                run_on_workers!(state.completed, state.workers; phase=:rank_download) do i
                    j = pipe.slot[i,c]
                    iszero(j) && return nothing
                    slot = pipe.workers[i].slots[j]
                    CUDA.synchronize(slot.copied; blocking=true)
                    forward && CUDA.record(slot.done, pipe.workers[i].down)
                    nothing
                end
                parts = map(i -> pipe.partial[i][pipe.slot[i,c]], state.schedule.parties[c])
                rank_shared_sum!(total, parts, state.nPoint; ntasks=8)
                if forward
                    copyto!(output, (c-1)*state.nPoint+1, total, 1, state.nPoint)
                end
            end
            if !forward
                run_on_workers!(state.completed, state.workers; phase=:rank_backproject) do i
                    j = pipe.slot[i,c]
                    iszero(j) && return nothing
                    shard = state.shards[i]
                    worker = pipe.workers[i]
                    slot = worker.slots[j]
                    if rhs
                        CUDA.wait(slot.ready, CUDA.stream())
                        if !isnothing(sqrt_weights)
                            slot.adc .*= shard.sqrt_weights
                            slot.adc .*= conj.(shard.sqrt_weights)
                        end
                    else
                        rank_async_copy!(slot.adc, total, worker.up)
                        CUDA.record(slot.back, worker.up)
                        CUDA.wait(slot.back, CUDA.stream())
                    end
                    rank_shared_local_adjoint!(shard, shard.execution, state.schedule.local_ranks[i,c],
                        slot.coil, slot.adc, weighted)
                    CUDA.record(slot.done, CUDA.stream())
                    # Forward downloads already imply completion of the map upload.
                    rhs && next_coil <= state.nCha && CUDA.synchronize(slot.ready; blocking=true)
                    nothing
                end
            end
            if next_coil <= state.nCha
                # The four-coil stride preserves worker parity. Refill this host
                # slot now, but wait on-device before overwriting the old map.
                rank_stage_coil!(state, pipe, a, next_coil, data)
                run_on_workers!(state.completed, state.workers; phase=:rank_prefetch) do i
                    j = pipe.slot[i,next_coil]
                    iszero(j) && return nothing
                    worker = pipe.workers[i]
                    slot = worker.slots[j]
                    CUDA.wait(slot.done, worker.load)
                    rank_upload_coil!(worker, slot, pipe, a, rhs)
                end
            end
        end
        # A GPU destination may still be reading the pinned sums on the
        # coordinator stream, independently of the worker events.
        forward && output isa CUDA.AnyCuArray && CUDA.synchronize()
    end
    return forward ? output : rank_shared_collect_image!(output, state)
end
