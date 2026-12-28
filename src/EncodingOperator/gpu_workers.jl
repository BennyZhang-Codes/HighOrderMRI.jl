mutable struct DistributedGPUWorker
    gpu_id  :: Int
    jobs    :: Channel{Any}
    results :: Channel{Any}
    task    :: Task
end


struct DistributedGPUWorkerError <: Exception
    gpu_id      :: Int
    worker_index:: Int
    phase       :: Symbol
    captured    :: CapturedException
end


"""
Warn when the default Julia thread pool cannot run every persistent GPU worker
on a separate thread.

Execution remains valid with fewer threads because CUDA work is asynchronous,
but kernel submission, host transfers, and synchronization can be launched in
waves. One additional coordinator thread is recommended for best overlap.
"""
function warn_if_insufficient_gpu_worker_threads(
    nWorker         :: Int;
    operation       :: Symbol = :multi_gpu,
    default_threads :: Int = Threads.nthreads(:default),
)
    nWorker > 0 || throw(ArgumentError("nWorker must be positive"))
    default_threads > 0 || throw(ArgumentError("default_threads must be positive"))

    sufficient = default_threads >= nWorker
    if !sufficient
        recommended_threads = nWorker + 1
        @warn(
            "Julia default thread count is smaller than the number of GPU workers; multi-GPU execution may be CPU-thread limited",
            operation,
            default_threads,
            gpu_workers=nWorker,
            recommended_threads,
            recommendation="restart Julia with --threads=$recommended_threads or set JULIA_NUM_THREADS=$recommended_threads",
        )
    end
    return sufficient
end


function Base.showerror(io::IO, err::DistributedGPUWorkerError)
    print(
        io,
        "Distributed GPU worker failed: ",
        "gpu=$(err.gpu_id), ",
        "worker=$(err.worker_index), ",
        "phase=$(err.phase)\n",
    )
    showerror(io, err.captured)
end


function DistributedGPUWorker(gpu_id::Int)
    jobs    = Channel{Any}(1)
    results = Channel{Any}(1)
    ready   = Channel{Any}(1)

    task = Threads.@spawn begin
        startup_result = try
            CUDA.device!(gpu_id)
            (:ok, nothing)
        catch err
            (:error, CapturedException(err, catch_backtrace()))
        end

        put!(ready, startup_result)
        startup_result[1] === :error && return nothing
        startup_result = nothing

        for job in jobs
            result = try
                # A persistent worker may predate closures created by later
                # top-level calls (for example, separate test files or REPL
                # invocations), so execute each submitted job in the latest
                # method world.
                (:ok, Base.invokelatest(job))
            catch err
                (:error, CapturedException(err, catch_backtrace()))
            end

            put!(results, result)

            job = nothing
            result = nothing
        end
    end

    status, payload = take!(ready)
    if status === :error
        wait(task)
        throw(DistributedGPUWorkerError(gpu_id, 0, :startup, payload))
    end

    # Wake the coordinator if a task exits before posting its reply.
    bind(results, task)
    return DistributedGPUWorker(gpu_id, jobs, results, task)
end


"""
    run_on_workers!(f, outputs, workers; phase=:unspecified)

Run `f(i)` on worker `i` and store the result in `outputs[i]`. Collect
all replies before propagating the first worker error. A reply means
the Julia call returned. The job must synchronize any CUDA work that
other workers or the caller depend on.
"""
function run_on_workers!(
    f       :: F,
    outputs :: AbstractVector,
    workers :: AbstractVector{DistributedGPUWorker};
    phase   :: Symbol = :unspecified,
    indices = eachindex(workers),
) where {F}

    @assert length(outputs) == length(workers)

    for i in indices
        worker = workers[i]
        isopen(worker.jobs) && !istaskdone(worker.task) ||
            throw(InvalidStateException("GPU worker $i stopped before $phase", :closed))
    end

    # A failed submission or output conversion must not leave old replies
    # in the one-slot queues used by the next job (including teardown).
    submitted = 0
    failure = nothing
    try
        for i in indices
            put!(workers[i].jobs, () -> f(i))
            submitted += 1
        end
    finally
        for k in 1:submitted
            i = indices[k]
            worker = workers[i]
            try
                status, payload = take!(worker.results)
                if status === :ok
                    outputs[i] = payload
                elseif status === :error
                    isnothing(failure) && (failure = DistributedGPUWorkerError(worker.gpu_id, i, phase, payload))
                else
                    error("Invalid distributed worker response: gpu=$(worker.gpu_id), status=$status")
                end
            catch err
                isnothing(failure) && (failure = err)
            end
        end
    end

    isnothing(failure) || throw(failure)
    return outputs
end


"""
    shutdown_distributed_workers!(workers)

Close the job queues and wait for the worker tasks to exit. Submit
device-specific cleanup jobs before closing the queues.
"""
function shutdown_distributed_workers!(workers::AbstractVector{DistributedGPUWorker})
    with_gpu_cleanup() do release
        for worker in workers
            isopen(worker.jobs) && release(close, worker.jobs)
        end
        for worker in workers
            release(wait, worker.task)
        end
    end
    return nothing
end
