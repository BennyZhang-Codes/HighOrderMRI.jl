# Backend-specific plans live in optional package extensions. The normal
# operator keeps ownership and worker scheduling in the existing backend.
function highorder_batched_workspace(plan, q, basis, csm, weights2, mask_idx, grid_size, batch; options=(;))
    cache = prepare_highorder_batched_workspace(plan, size(q, 1), mask_idx, grid_size, batch; options)
    try
        return bind_highorder_batched_workspace(cache, q, basis, csm, weights2)
    catch
        release_highorder_batched_cache!(cache; setup_failed=true)
        rethrow()
    end
end


function release_highorder_batched_cache! end
function prepare_highorder_batched_workspace(plan, nt, mask_idx, grid_size, batch; options=(;))
    throw(ArgumentError("normal_method=:batched requires the supported NonuniformFFTs CUDA backend; load NonuniformFFTs and select its AbstractNFFTs backend"))
end

function bind_highorder_batched_workspace end
function highorder_batched_normal! end
function highorder_batched_adjoint! end
function highorder_batched_forward! end
function rank_batch_forward! end
function rank_batch_adjoint! end


function release_highorder_spatial_basis!(basis)
    CUDA.unsafe_free!(basis)
    return nothing
end

function release_highorder_spatial_basis!(basis::PackedSpatialBasis)
    _packed_spatial_release!(basis)
    return nothing
end


release_highorder_batched_workspace!(workspace) = nothing

is_rank_batched(options) = get(options, :schedule, nothing) === :coil_rank_batched
local_channel_storage(options) = get(options, :channel_storage, nothing) === :local

function validate_highorder_normal_options(method, options, distribution=:single, batch=8)
    isempty(options) && return nothing
    rank = distribution === :rank && method === :standard
    rank || method === :batched || throw(ArgumentError("normal_options requires batched or rank-sharded execution"))
    allowed = rank ? (:fft, :native_ptx, :vkfft_library, :schedule, :coefficient_cache_bytes) :
        (:fft, :native_ptx, :vkfft_library, :coefficient_cache_bytes, :channel_storage, :gather)
    all(key -> key in allowed, keys(options)) || throw(ArgumentError("unsupported normal_options key"))
    if haskey(options, :schedule)
        options.schedule in (:balanced, :coil_rank, :coil_rank_compact, :coil_rank_batched) ||
            throw(ArgumentError("unsupported rank schedule: $(options.schedule)"))
    end
    if rank && !is_rank_batched(options) && haskey(options, :coefficient_cache_bytes)
        throw(ArgumentError("rank coefficient caching requires schedule=:coil_rank_batched"))
    end
    if haskey(options, :channel_storage)
        distribution === :channel && local_channel_storage(options) ||
            throw(ArgumentError("channel_storage=:local requires batched channel execution"))
    end
    if haskey(options, :gather)
        local_channel_storage(options) && options.gather === :cooperative && batch == 4 ||
            throw(ArgumentError("gather=:cooperative requires channel_storage=:local and a four-coil batch"))
    end
    fft = get(options, :fft, :cufft)
    rank && fft !== :vkfft_pruned && throw(ArgumentError("rank normal_options requires fft=:vkfft_pruned"))
    fft in (:cufft, :vkfft_pruned) || throw(ArgumentError("normal_options.fft must be :cufft or :vkfft_pruned"))
    if fft === :cufft
        keys(options) == (:fft,) || throw(ArgumentError("native resources require fft=:vkfft_pruned"))
    else
        for key in (:native_ptx, :vkfft_library)
            path = get(options, key, nothing)
            path isa AbstractString && isfile(path) || throw(ArgumentError("normal_options.$key must name an existing experimental resource"))
        end
        budget = get(options, :coefficient_cache_bytes, 0)
        is_rank_batched(options) && !(budget isa Integer && budget > 0) &&
            throw(ArgumentError("coil_rank_batched requires a positive coefficient_cache_bytes budget"))
        budget isa Integer && budget >= 0 || throw(ArgumentError("coefficient_cache_bytes must be a nonnegative integer"))
    end
    return nothing
end
