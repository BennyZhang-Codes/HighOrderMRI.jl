joint_release!(::Nothing) = nothing
joint_release!(::Array) = nothing
joint_release!(a::CuArray) = CUDA.unsafe_free!(a)
joint_synchronize(::Type{Array}) = nothing
joint_synchronize(::Type{CuArray}) = CUDA.synchronize()

"""
    allocate_pinned_array!(buffers, T, dims...)

Allocate portable page-locked host memory and append its handle to
`buffers`. The returned `Array{T}` borrows this allocation. Finish all
transfers before calling `free_pinned_buffers!(buffers)`.
"""
function allocate_pinned_array!(
    buffers,
    ::Type{T},
    dims :: Int...,
    ) where T
    bytes = Base.checked_mul(prod(dims), sizeof(T))
    buffer = CUDA.alloc(CUDA.HostMemory, bytes, CUDA.MEMHOSTALLOC_PORTABLE)
    push!(buffers, buffer)
    return unsafe_wrap(Array, Ptr{T}(pointer(buffer)), dims; own=false)
end

const _dual_region_pinned_array! = allocate_pinned_array!

"""
    free_pinned_buffers!(buffers; setup_failed=false)

Release the raw host allocations and clear `buffers`. These allocations
have no finalizer. Attempt every release before reporting any CUDA errors
in a `CompositeException`. During setup, log cleanup failures so the
original allocation error reaches the caller. All borrowed arrays become invalid.
"""
function free_pinned_buffers!(buffers; setup_failed=false)
    failures = CompositeException()
    for buffer in buffers
        try
            CUDA.free(buffer)
        catch err
            push!(failures, err)
        end
    end
    empty!(buffers)
    if !isempty(failures)
        setup_failed || throw(failures)
        @warn "Failed to release pinned host buffers during setup" exception=failures
    end
    return nothing
end

# Record each allocation until the completed worker takes ownership. On a
# setup error, queued copies must finish before their buffers can be freed.
function with_worker_buffers(f)
    buffers = Union{CuArray,PackedSpatialBasis}[]
    own(a) = (push!(buffers, a); a)
    try
        return f(own)
    catch
        try
            CUDA.device_synchronize(; blocking=true)
        catch err
            @warn "Failed to synchronize a worker during setup cleanup" exception=(err, catch_backtrace())
        end
        for buffer in Iterators.reverse(buffers)
            try
                release_projection_storage!(buffer)
            catch err
                @warn "Failed to release a worker buffer during setup" exception=(err, catch_backtrace())
            end
        end
        rethrow()
    end
end
