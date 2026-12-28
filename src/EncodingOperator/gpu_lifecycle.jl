"""
    with_gpu_cleanup(f; setup_failed=false)

Run independent cleanup steps with `f(release)`. A call to `release(g, args...)`
records a failure and lets the next step run. Report errors after cleanup,
or log them when the constructor is already unwinding.
"""
function with_gpu_cleanup(f; setup_failed=false)
    failures = CompositeException()
    function release(g, args...)
        try
            g(args...)
        catch err
            if setup_failed
                @warn "GPU cleanup failed during operator setup" exception=(err, catch_backtrace())
            else
                push!(failures, err)
            end
        end
        return nothing
    end
    f(release)
    isempty(failures) || throw(length(failures) == 1 ? only(failures) : failures)
    return nothing
end

release_worker_buffer!(buffer::CuArray) = CUDA.unsafe_free!(buffer)

"""
    with_worker_buffers(f)

Track new device buffers with `own(buffer)` until `f(own)` returns their
owner. On failure, wait for outstanding copies before freeing the buffers.
Never register arrays borrowed from the caller.
"""
function with_worker_buffers(f)
    buffers = AbstractArray[]
    own(a) = (push!(buffers, a); a)
    try
        return f(own)
    catch
        with_gpu_cleanup(; setup_failed=true) do release
            release(() -> CUDA.device_synchronize(; blocking=true))
            for buffer in Iterators.reverse(buffers)
                release(release_worker_buffer!, buffer)
            end
        end
        rethrow()
    end
end

# A failed setup can leave only a prefix of the workers running. Each
# worker owns its shard until it replies, even if a peer has failed.
function release_gpu_workers!(f, release, workers, phase)
    # A terminated task cannot reply. Keep the original shard indices.
    active = findall(w -> isopen(w.jobs) && !istaskdone(w.task), workers)
    started = fill(false, length(workers))
    release() do
        completed = Vector{Nothing}(undef, length(workers))
        run_on_workers!(completed, workers; phase, indices=active) do i
            started[i] = true
            f(i)
            return nothing
        end
    end
    release(shutdown_distributed_workers!, workers)
    # After all tasks have stopped, the coordinator can take over an
    # orphaned shard. Its transfers may have used a different stream.
    for i in eachindex(workers)
        started[i] && continue
        release() do
            CUDA.device!(workers[i].gpu_id) do
                CUDA.device_synchronize(; blocking=true)
                f(i)
            end
        end
    end
    return nothing
end

"""
    close_gpu_backend!(state, phase)

Release device shards on their workers, join the tasks and then release
coordinator storage. A partially released backend cannot be used again.
"""
function close_gpu_backend!(state, phase)
    state.released && return nothing
    state.released = true
    with_gpu_cleanup() do release
        release_gpu_workers!(release, state.workers, phase) do i
            release_gpu_shard!(state, i)
        end
        empty!(state.shards)
        empty!(state.workers)
        release(release_gpu_coordinator!, state)
    end
    return nothing
end
