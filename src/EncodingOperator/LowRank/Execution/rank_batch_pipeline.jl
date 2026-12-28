# The primary computes the first modes of one four-coil batch per peer.
# All other batches remain on their owner and need no ADC reduction.
struct RankBatchWorker
    shadow   :: Vector{CuMatrix{ComplexF32}}
    ready    :: Vector{CUDA.CuEvent}
    sent     :: Vector{CUDA.CuEvent}
    received :: Vector{CUDA.CuEvent}
    down     :: CUDA.CuStream
    up       :: CUDA.CuStream
end

struct RankBatchPipeline
    workers :: Vector{RankBatchWorker}
    buffers :: Vector{CUDA.HostMemory}
    partial :: Vector{Vector{ComplexF32}}
    images  :: Vector{Vector{ComplexF32}}
end

# Two four-coil ADC windows per peer and one masked image per worker plus input.
function rank_batch_host_bytes(nworker, nv, nt)
    return sizeof(ComplexF32) * (8big(nt)*(nworker-1) + big(nv)*(nworker+1))
end

function RankBatchPipeline(nworker, nv, nt)
    peers = nworker-1
    workers = Vector{RankBatchWorker}(undef, nworker)
    buffers = sizehint!(CUDA.HostMemory[], 2peers+nworker+1)
    pinned(n) = allocate_pinned_array!(buffers, ComplexF32, n)
    try
        partial = [pinned(4nt) for _ in 1:2peers]
        # One masked input followed by one output per worker.
        images = [pinned(nv) for _ in 1:nworker+1]
        return RankBatchPipeline(workers, buffers, partial, images)
    catch
        free_pinned_buffers!(buffers; setup_failed=true)
        rethrow()
    end
end

function Base.close(pipe::RankBatchPipeline)
    empty!(pipe.images)
    empty!(pipe.partial)
    empty!(pipe.workers)
    free_pinned_buffers!(pipe.buffers)
    return nothing
end

function rank_batch_worker(shard, peers, primary, own)
    # Only the primary continues to overwrite channel while an earlier
    # batch is still being copied on the download stream.
    count = primary ? peers : 0
    shadow = [own(similar(shard.execution.channel)) for _ in 1:count]
    events(n) = [CUDA.CuEvent() for _ in 1:n]
    return RankBatchWorker(shadow, events(count), events(max(count,1)), events(count),
        CUDA.CuStream(), CUDA.CuStream())
end

function release_rank_slots!(worker::RankBatchWorker)
    foreach(CUDA.unsafe_free!, worker.shadow)
    empty!(worker.shadow)
    return nothing
end

function rank_batch_csm(csm, schedule, i)
    batches = i == 1 ? first.(schedule.batches) : schedule.batches[i-1]
    nv = size(csm, 1)
    local_csm = CuMatrix{ComplexF32}(undef, nv, 4*length(batches))
    try
        if batches isa UnitRange
            copyto!(local_csm, 1, csm, 1+4nv*(first(batches)-1), length(local_csm))
        else
            # The primary takes only the first batch of each peer.
            for (k, batch) in enumerate(batches)
                copyto!(local_csm, 1+4nv*(k-1), csm, 1+4nv*(batch-1), 4nv)
            end
        end
    catch
        CUDA.unsafe_free!(local_csm)
        rethrow()
    end
    return local_csm
end

# The primary and its peer share the first batch. Their mode ranges
# partition 1:R even though the peer also holds all R modes for local work.
function rank_batch_emit!(shard, pipe, schedule, i, signal, weighted)
    w, worker = shard.execution, pipe.workers[i]
    x, y = shard.workspace.x_input, shard.workspace.x_output
    if i == 1
        for (j, r) in enumerate(schedule.shared)
            rank_batch_forward!(w, x, 4*(j-1), 1:r)
            copyto!(worker.shadow[j], w.channel)
            CUDA.record(worker.ready[j], CUDA.stream())
            CUDA.wait(worker.ready[j], worker.down)
            rank_async_copy!(pipe.partial[j], worker.shadow[j], worker.down)
            CUDA.record(worker.sent[j], worker.down)
        end
    else
        j = i-1
        rank_batch_forward!(w, x, 0, schedule.shared[j]+1:size(w.q,2))
        rank_async_copy!(pipe.partial[length(schedule.shared)+j], w.channel, CUDA.stream())
        CUDA.record(worker.sent[1], CUDA.stream())
        for (k, batch) in enumerate(Iterators.drop(schedule.batches[j], 1))
            rank_batch_forward!(w, x, 4k, axes(w.q,2))
            if isnothing(signal)
                rank_batch_adjoint!(y, w, 4k, axes(w.q,2), weighted)
            else
                n = length(w.channel)
                copyto!(signal, 1+n*(batch-1), w.channel, 1, n)
            end
        end
    end
    return nothing
end

function rank_batch_collect!(shard, worker, total, j, r, primary, weighted)
    w, y = shard.execution, shard.workspace.x_output
    if primary
        rank_async_copy!(worker.shadow[j], total, worker.up)
        CUDA.record(worker.received[j], worker.up)
        CUDA.wait(worker.received[j], CUDA.stream())
        copyto!(w.channel, worker.shadow[j])
        rank_batch_adjoint!(y, w, 4*(j-1), 1:r, weighted)
    else
        rank_async_copy!(w.channel, total, CUDA.stream())
        rank_batch_adjoint!(y, w, 0, r+1:size(w.q,2), weighted)
    end
    return nothing
end

# Adjoint and RHS read the same measured samples on both halves of a
# split batch. Reuse the pinned sum buffers without changing caller data.
function rank_batch_rhs!(state, pipe, data, sqrt_weights, weighted_rhs)
    schedule = state.schedule
    n = 4*state.nPoint
    count = min(length(pipe.partial), state.nCha÷4)
    Threads.@threads for j in 1:count
        copyto!(pipe.partial[j], 1, data, 1+n*(j-1), n)
    end
    run_on_workers!(state.completed, state.workers; phase=:rank_batch_rhs) do i
        shard = state.shards[i]
        w, y = shard.execution, shard.workspace.x_output
        fill!(y, 0)
        if !isnothing(sqrt_weights)
            isempty(shard.sqrt_weights) && (shard.sqrt_weights = similar(w.weights2, ComplexF32))
            copyto!(shard.sqrt_weights, sqrt_weights)
        end
        batches = i == 1 ? first.(schedule.batches) : schedule.batches[i-1]
        for (k, batch) in enumerate(batches)
            if batch <= count
                rank_async_copy!(w.channel, pipe.partial[batch], CUDA.stream())
            else
                copyto!(w.channel, 1, data, 1+n*(batch-1), n)
            end
            if weighted_rhs
                w.channel .*= w.weights2
            elseif !isnothing(sqrt_weights)
                w.channel .*= shard.sqrt_weights
                w.channel .*= conj.(shard.sqrt_weights)
            end
            modes = i == 1 ? (1:schedule.shared[k]) :
                k == 1 ? (schedule.shared[i-1]+1:size(w.q,2)) : axes(w.q,2)
            rank_batch_adjoint!(y, w, 4*(k-1), modes, false)
        end
        nothing
    end
    return nothing
end

"""
    rank_pipeline_product!(output, state, pipe::RankBatchPipeline, x, data, ...)

Apply the shared encoding, its adjoint or the weighted normal operator.
Only split batches cross devices. Sum their partial ADC predictions before
applying the weights and either adjoint to retain the cross-rank terms.
"""
function rank_pipeline_product!(output, state, pipe::RankBatchPipeline, x, data,
    sqrt_weights, weighted_rhs, forward)
    if !isnothing(data)
        rank_batch_rhs!(state, pipe, data, sqrt_weights, weighted_rhs)
        return rank_shared_collect_image!(output, state)
    end
    shared_image_input!(state, x)
    schedule = state.schedule
    weighted = !isempty(state.weights2)
    signal = forward ? (output isa CUDA.AnyCuArray ? Vector{ComplexF32}(undef, length(output)) : output) : nothing
    run_on_workers!(state.completed, state.workers; phase=:rank_batch_forward) do i
        shard = state.shards[i]
        copyto!(shard.workspace.x_input, state.host_input)
        forward || fill!(shard.workspace.x_output, 0)
        rank_batch_emit!(shard, pipe, schedule, i, signal, weighted)
    end
    for (j, r) in enumerate(schedule.shared)
        run_on_workers!(state.completed, state.workers; phase=:rank_batch_download) do i
            if i == 1 || i == j+1
                CUDA.synchronize(pipe.workers[i].sent[i == 1 ? j : 1]; blocking=true)
            end
            nothing
        end
        total = pipe.partial[j]
        rank_shared_sum!(total, (total, pipe.partial[length(schedule.shared)+j]), length(total); ntasks=6)
        if forward
            offset = length(total)*(first(schedule.batches[j])-1)
            copyto!(signal, offset+1, total, 1, length(total))
        else
            run_on_workers!(state.completed, state.workers; phase=:rank_batch_adjoint) do i
                if i == 1 || i == j+1
                    rank_batch_collect!(state.shards[i], pipe.workers[i], total, j, r, i == 1, weighted)
                end
                nothing
            end
        end
    end
    forward || return rank_shared_collect_image!(output, state)
    signal === output || copyto!(output, signal)
    return output
end
