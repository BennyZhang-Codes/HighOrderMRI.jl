"""
    lowrank_layout(method, strategy, policy, shared_rank_max)

Resolve the factor layout and rank limit before building the basis.
Only `method=:per_readout` uses a separate spatial basis per readout.
For Direct Shared, `strategy=:per_readout` tests each readout against
the same spatial basis.

An omitted rank limit stays unset for Dual Region and defaults to 128
for the other builders that use a shared rank.
"""
function lowrank_layout(
    method,
    strategy,
    policy,
    shared_rank_max,
    )
    method in (:per_readout, :incremental_shared, :direct_shared) || throw(ArgumentError(
        "method must be :per_readout, :incremental_shared or :direct_shared"))
    if method === :direct_shared
        strategy = isnothing(strategy) ? :per_readout : strategy
        strategy in (:per_readout, :global) || throw(ArgumentError(
            "Direct Shared strategy must be :per_readout or :global"))
    else
        isnothing(strategy) || throw(ArgumentError("strategy requires method=:direct_shared"))
    end
    basis_layout = method === :per_readout ? :per_readout : :shared
    use_joint_basis = method === :direct_shared
    use_joint_adaptive_basis = use_joint_basis && strategy === :global
    if policy !== nothing
        use_joint_adaptive_basis && policy in (:dual_region, :weighted_cur) ||
            throw(ArgumentError("policy must be :dual_region or :weighted_cur and requires method=:direct_shared, strategy=:global"))
    end
    dual_region = policy === :dual_region
    weighted_cur = policy === :weighted_cur
    region_weighted = dual_region || weighted_cur
    rank_cap = isnothing(shared_rank_max) && !dual_region ? 128 : shared_rank_max
    return (; basis_layout, use_joint_basis, use_joint_adaptive_basis, dual_region,
        weighted_cur, region_weighted, rank_cap)
end

"""
    lowrank_normal_options(distribution, method, options, gpus)

Resolve the distribution before deciding where the master factors live.
An explicit `:rank` without a schedule keeps the original rank partition.
The rank backend checks the layout, ADC batch and native resources.
"""
function lowrank_normal_options(distribution, method, options, gpus)
    distribution === :auto || return distribution, options
    if length(gpus) > 1 && method === :standard && get(options, :fft, nothing) === :vkfft_pruned
        haskey(options, :schedule) || (options = (; options..., schedule=:coil_rank))
        return :rank, options
    end
    return :single, options
end

"""Check backend options and determine which factors must remain on the host."""
function lowrank_storage_options(
    arrayType,
    basis_layout;
    rsvd_finalize,
    rsvd_backend,
    rsvd_distribution,
    normal_distribution,
    normal_sample_batch_size,
    normal_method,
    normal_coil_batch_size,
    normal_options,
    per_readout_storage,
    per_readout_host_cache_bytes,
    per_readout_cache_size,
    per_readout_gather,
    )
    rsvd_finalize in (:svd, :gram) || throw(ArgumentError("rsvd_finalize must be :svd or :gram, " * "got $rsvd_finalize"))
    rsvd_backend in (:auto, :chunked, :kernel) || throw(ArgumentError("Unsupported rsvd_backend=$rsvd_backend"))
    rsvd_distribution in (:auto, :single, :voxel) || throw(ArgumentError("Unsupported rsvd_distribution=$rsvd_distribution; " * "expected :auto, :single, or :voxel"))
    normal_distribution in (:single, :channel, :readout, :rank) || throw(ArgumentError("Unsupported normal_distribution=$normal_distribution; expected :auto, :single, :channel, :readout, or :rank"))
    normal_sample_batch_size > 0 || throw(ArgumentError("normal_sample_batch_size must be positive"))
    normal_method in (:standard, :batched) || throw(ArgumentError("normal_method must be :standard or :batched"))
    normal_coil_batch_size > 0 || throw(ArgumentError("normal_coil_batch_size must be positive"))
    validate_highorder_normal_options(normal_method, normal_options, normal_distribution, normal_coil_batch_size)
    local_channels = local_channel_storage(normal_options)
    host_master = normal_distribution === :rank || local_channels
    normal_distribution === :readout && basis_layout !== :per_readout &&
        throw(ArgumentError("normal_distribution=:readout requires method=:per_readout"))
    per_readout_storage in (:gpu, :cpu, :regenerate) || throw(ArgumentError("per_readout_storage must be :gpu, :cpu, or :regenerate"))
    per_readout_host_cache_bytes >= 0 || throw(ArgumentError("per_readout_host_cache_bytes must be non-negative"))
    per_readout_cache_size > 0 || throw(ArgumentError("per_readout_cache_size must be positive"))
    per_readout_gather in (:pipeline, :synchronous) || throw(ArgumentError("per_readout_gather must be :pipeline or :synchronous"))
    if per_readout_storage in (:cpu, :regenerate)
        basis_layout === :per_readout || throw(ArgumentError("CPU factor storage requires method=:per_readout"))
        arrayType == CuArray || throw(ArgumentError("CPU factor storage with a GPU cache requires arrayType=CuArray"))
    end
    return (; local_channels, host_master)
end

"""
    lowrank_basis_options(T, layout, nSam, nDyn; kwargs...)

Validate the requested factor layout and construction settings. Initialize
the optional Global report before checking the policy-specific options.
"""
function lowrank_basis_options(
    ::Type{T},
    layout,
    nSam,
    nDyn;
    shared_readout_count,
    shared_fit_samples,
    global_basis_rank,
    global_basis_tol,
    global_basis_weights,
    global_basis_coil_weighting,
    joint_basis_report,
    epsilon_H,
    joint_roi_tol,
    adaptive_options,
    rsvd_chunk,
    ) where T
    (; basis_layout, use_joint_basis, use_joint_adaptive_basis, weighted_cur, region_weighted, rank_cap) = layout
    sampled_shared = shared_fit_samples !== nothing
    shared_readout_count === nothing || (sampled_shared && 1 <= shared_readout_count <= nDyn) ||
        throw(ArgumentError("shared_readout_count requires shared_fit_samples and must lie in 1:nDyn"))
    sampled_shared && shared_fit_samples <= 0 && throw(ArgumentError("shared_fit_samples must be positive"))
    if sampled_shared
        !use_joint_basis && basis_layout === :shared ||
            throw(ArgumentError("sampled shared construction requires method=:incremental_shared"))
    end
    global_basis_rank === nothing || global_basis_rank > 0 || throw(ArgumentError("global_basis_rank must be positive"))
    global_basis_rank !== nothing && global_basis_tol !== nothing &&
        throw(ArgumentError("choose global_basis_rank or global_basis_tol, not both"))
    recompress = global_basis_tol !== nothing || global_basis_rank !== nothing
    (global_basis_weights !== nothing || global_basis_coil_weighting) && !recompress &&
        throw(ArgumentError("compression weights require global_basis_tol or global_basis_rank"))
    if global_basis_weights !== nothing
        normalized_shared_weights(global_basis_weights, nSam*nDyn, "global_basis_weights")
    end
    if use_joint_adaptive_basis
        isnothing(joint_basis_report) || (joint_basis_report[] = (
            construction_status=:not_computed, empirical_status=:not_evaluated,
            certification_status=:not_requested, external_audit_status=:not_requested,
            error_metric=region_weighted ? :dual_region_relative_frobenius : :global_relative_frobenius, failure_reason=:not_completed, rank=0))
        isnothing(epsilon_H) && throw(ArgumentError("Direct Shared Global requires epsilon_H"))
        isfinite(epsilon_H) && 0 < epsilon_H < 1 || throw(ArgumentError("epsilon_H must lie in (0,1)"))
        isnothing(joint_roi_tol) || throw(ArgumentError("Direct Shared Global uses global H error, not joint_roi_tol"))
        any(k -> k in (:epsilon_H, :arrayType, :seed, :chunk_size, :rank_max), keys(adaptive_options)) &&
            throw(ArgumentError("Use the constructor keywords for epsilon_H, arrayType, rsvd_seed, rsvd_chunk and shared_rank_max"))
        if weighted_cur
            T === Float32 || throw(ArgumentError("weighted CUR construction requires Float32 physical inputs"))
            all(k -> k in _WEIGHTED_CUR_OPTIONS, keys(adaptive_options)) ||
                throw(ArgumentError("Unsupported weighted CUR adaptive_options. Supported keywords: $_WEIGHTED_CUR_OPTIONS"))
            _weighted_cur_validate(epsilon_H, rank_cap, get(adaptive_options, :fixed_rank, nothing),
                get(adaptive_options, :spatial_storage, :dense), get(adaptive_options, :memory_fraction, 0.7),
                get(adaptive_options, :max_memory_bytes, nothing), get(adaptive_options, :max_seconds, 1800.0),
                rsvd_chunk)
        end
    else
        isnothing(epsilon_H) && isempty(adaptive_options) || throw(ArgumentError("epsilon_H and adaptive_options require method=:direct_shared, strategy=:global"))
    end
    if basis_layout === :per_readout
        !recompress || throw(ArgumentError("method=:per_readout does not support global recompression"))
    end
    return (; sampled_shared, recompress)
end

"""Bound the shared rank and rSVD chunk size after validating the execution and physical inputs."""
function lowrank_basis_limits(
    ::Type{T},
    layout,
    nSam,
    nDyn,
    nVox;
    L_rank,
    rsvd_chunk,
    rsvd_oversample,
    global_basis_tol,
    verbose,
    ) where T
    (; basis_layout, use_joint_basis, rank_cap) = layout
    if basis_layout === :shared && !isnothing(rank_cap)
        @assert rank_cap > 0 "shared_rank_max must be positive"
    end
    isnothing(global_basis_tol) || global_basis_tol >= zero(T) || throw(ArgumentError("global_basis_tol must be non-negative"))
    @assert rsvd_chunk > 0 "rsvd_chunk must be positive for chunked rSVD"
    @assert L_rank > 0 "L_rank must be positive"
    @assert rsvd_oversample >= 0 "rsvd_oversample must be non-negative"

    L_total = L_rank + rsvd_oversample

    if !use_joint_basis
        @assert L_total <= min(nSam, nVox) "L_rank + rsvd_oversample exceeds matrix dimensions"
    end

    rsvd_chunk = min(rsvd_chunk, nVox)

    max_possible_shared_rank = use_joint_basis ? min(nVox, nSam * nDyn) : min(nVox, L_rank * nDyn)
    effective_shared_rank_max = isnothing(rank_cap) ? max_possible_shared_rank : min(rank_cap, max_possible_shared_rank)
    if verbose && basis_layout === :shared && !isnothing(rank_cap) && effective_shared_rank_max != rank_cap
        @info("Clamping shared_rank_max", requested=rank_cap, effective=effective_shared_rank_max, max_possible=max_possible_shared_rank)
    end
    return (; effective_shared_rank_max, rsvd_chunk)
end

"""
    lowrank_execution(T, arrayType, gpus, layout, dims, nSam, nDyn, nCol; kwargs...)

Check the basis and normal operator settings before creating GPU workers.
Return the primary device, the rSVD backend and the flags for CUDA and
voxel distribution. With `rsvd_distribution=:auto`, only a multi-GPU
kernel rSVD with Gram finalization splits the voxels across devices.
"""
function lowrank_execution(
    ::Type{T},
    arrayType,
    gpus,
    layout,
    dims,
    nSam,
    nDyn,
    nCol;
    recompress,
    normal_method,
    normal_distribution,
    normal_coil_batch_size,
    normal_options,
    normal_sample_batch_size,
    rsvd_distribution,
    rsvd_backend,
    rsvd_finalize,
    shared_noadd_check,
    per_readout_storage,
    ) where T
    (; basis_layout, use_joint_basis, use_joint_adaptive_basis) = layout
    nX, nY, nZ = dims
    isempty(gpus) && throw(ArgumentError("gpus must contain at least one GPU id"))
    length(unique(gpus)) == length(gpus) || throw(ArgumentError("gpus contains duplicate GPU ids: $gpus"))

    is_gpu = arrayType == CuArray
    if use_joint_basis
        !recompress || throw(ArgumentError("method=:direct_shared does not allow post-validation global recompression"))
        rsvd_distribution !== :voxel || throw(ArgumentError("Direct Shared setup uses the primary device; use rsvd_distribution=:auto or :single"))
        nCol <= typemax(Int32) || throw(ArgumentError("Direct Shared grid indices exceed Int32"))
    end
    primary_gpu = first(gpus)
    if normal_method === :batched
        normal_coil_batch_size in (2, 4, 8) || throw(ArgumentError("normal_coil_batch_size must be 2, 4 or 8 for batched execution"))
        is_gpu && T === Float32 && nZ > 1 && basis_layout === :shared &&
            normal_distribution in (:single, :channel) || throw(ArgumentError(
                "normal_method=:batched requires 3D Float32 CUDA shared factors and normal_distribution=:single or :channel"))
    end
    if normal_distribution in (:channel, :readout, :rank)
        is_gpu || throw(ArgumentError("normal_distribution=$normal_distribution requires arrayType=CuArray"))
        length(gpus) >= 2 || throw(ArgumentError("normal_distribution=$normal_distribution requires at least two GPUs"))
    end
    rsvd_backend = rsvd_backend === :auto ? (is_gpu ? :kernel : :chunked) : rsvd_backend
    use_distributed_rsvd =
        !use_joint_basis && (rsvd_distribution === :voxel || (rsvd_distribution === :auto && is_gpu && length(gpus) > 1 && rsvd_finalize === :gram && rsvd_backend === :kernel))

    if normal_distribution === :rank
        isempty(normal_options) || validate_rank_pruned(T, (nX, nY, nZ), nSam*nDyn, normal_sample_batch_size)
        basis_layout === :shared && (use_distributed_rsvd || use_joint_adaptive_basis) || throw(ArgumentError(
            "normal_distribution=:rank requires shared, voxel-distributed rSVD or Direct Shared Global"))
    end

    if shared_noadd_check
        use_distributed_rsvd && basis_layout === :shared || throw(ArgumentError(
            "shared_noadd_check requires voxel-distributed shared rSVD"))
    end

    if use_distributed_rsvd
        is_gpu || throw(ArgumentError("rsvd_distribution=:voxel requires arrayType=CuArray"))
        rsvd_finalize === :gram || throw(ArgumentError("Multi-GPU voxel-distributed rSVD currently requires " * "rsvd_finalize=:gram"))
        rsvd_backend in (:kernel, :chunked) || throw(ArgumentError("Multi-GPU voxel-distributed rSVD currently requires " * "rsvd_backend=:kernel or :chunked"))
    end
    if per_readout_storage === :regenerate
        use_distributed_rsvd && rsvd_backend === :kernel || throw(ArgumentError(
            "per_readout_storage=:regenerate requires voxel-distributed kernel/Gram rSVD; use rsvd_distribution=:voxel, rsvd_backend=:kernel, rsvd_finalize=:gram"))
    end
    return (; is_gpu, primary_gpu, rsvd_backend, use_distributed_rsvd)
end
