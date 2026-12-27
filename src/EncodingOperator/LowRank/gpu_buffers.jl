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
    free_pinned_buffers!(buffers)

Release the raw host allocations and clear `buffers`. These allocations
have no finalizer. Attempt every release before reporting any CUDA errors
in a `CompositeException`. All borrowed arrays become invalid.
"""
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
