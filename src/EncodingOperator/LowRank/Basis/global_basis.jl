"""Charge the masked inputs to the W-CUR host budget before copying them."""
function check_weighted_cur_input_budget(
    ::Type{T},
    gpus,
    dims,
    nCha,
    nVox,
    nCol,
    residual_term_range,
    concomitant,
    adaptive_options,
    joint_basis_report,
    ) where T
    nTerm, nSam, nDyn = dims
    memory = _weighted_cur_memory(gpus;
        memory_fraction=get(adaptive_options, :memory_fraction, 0.7),
        max_memory_bytes=get(adaptive_options, :max_memory_bytes, nothing))
    # Account for the masked host copies and the temporary array produced
    # by indexing the coil maps before the phase-builder budget is applied.
    nPoint = BigInt(nSam)*nDyn
    residual_count = length(residual_term_range) + (isnothing(concomitant) ? 0 : 4)
    preparation_bytes = BigInt(nVox)*(2sizeof(Complex{T})*nCha +
        sizeof(T)*(nTerm+3residual_count+5) + 4sizeof(Int)) +
        nPoint*sizeof(T)*(2nTerm+3residual_count+2) + BigInt(nCol)
    if preparation_bytes > memory.host_budget
        if !isnothing(joint_basis_report)
            joint_basis_report[] = merge(joint_basis_report[], (; policy=:weighted_cur,
                construction_status=:budget_exhausted, failure_reason=:memory_budget,
                memory=merge(memory, (; preparation_bytes))))
        end
        error("Weighted CUR basis construction failed: memory_budget")
    end
    return (; memory.host_available, memory.host_budget, preparation_bytes)
end

"""
    global_shared_basis(T, layout, inputs; kwargs...)

Build the residual factors and return the rank and sampled errors. Only
the executor folds the zeroth-order phase and grid correction into Q.
Keep large arrays out of the caller's report, including on failure.
"""
function global_shared_basis(
    ::Type{T},
    layout,
    inputs;
    arrayType,
    gpus,
    host_master,
    pipeline_packed,
    extra_host_bytes,
    effective_shared_rank_max,
    epsilon_H,
    rsvd_seed,
    rsvd_chunk,
    adaptive_options,
    joint_basis_report,
    verbose,
    ) where T
    (; weighted_cur, dual_region, region_weighted, rank_cap) = layout
    times_host = inputs.times_host
    direct = haskey(inputs, :grid)
    if !direct
        (; fieldmap_host, bf_err_host, kspha_err_host) = inputs
    end
    if weighted_cur
        host_bytes = sizeof(inputs.csm_host) + sizeof(inputs.mask_idx_host) + sizeof(times_host) + extra_host_bytes
        if direct
            host_bytes += sizeof(inputs.kspha)
        else
            host_bytes += inputs.basis_bytes + sizeof(fieldmap_host) + sizeof(bf_err_host) + sizeof(kspha_err_host)
        end
        options = (; epsilon_H, arrayType, gpus, host_master, pipeline_packed,
            host_budget_snapshot=get(inputs, :host_budget_snapshot, nothing),
            resident_shards=get(inputs, :resident_shards, false),
            rank_max=rank_cap, seed=rsvd_seed, chunk_size=rsvd_chunk, resident_host_bytes=host_bytes,
            adaptive_options...)
        result = if direct
            (; grid, kspha, fieldmap, mask_idx_host, terms) = inputs
            input_bytes = big(sizeof(T))*(length(times_host)+length(mask_idx_host))*(length(terms)+1)
            _weighted_cur_from_features(times_host, input_bytes; options...) do
                weighted_cur_phase_matrices(grid, kspha, times_host, fieldmap, mask_idx_host, terms)
            end
        else
            joint_weighted_cur_spatial_basis(times_host, fieldmap_host, bf_err_host, kspha_err_host; options...)
        end
    elseif dual_region
        allowed = (:max_extra_tiers, :max_seconds, :memory_fraction, :max_memory_bytes, :spatial_storage)
        all(k -> k in allowed, keys(adaptive_options)) ||
            throw(ArgumentError("Unsupported dual-region adaptive_options. Supported keywords: $allowed"))
        result = joint_dual_region_spatial_basis(times_host, fieldmap_host, bf_err_host, kspha_err_host;
            epsilon_H, arrayType, gpus, host_master,
            rank_max=rank_cap, seed=rsvd_seed, verbose, chunk_size=rsvd_chunk, adaptive_options...)
    else
        result = joint_adaptive_spatial_basis(times_host, fieldmap_host, bf_err_host, kspha_err_host;
            epsilon_H, arrayType, rank_max=effective_shared_rank_max,
            seed=rsvd_seed, chunk_size=rsvd_chunk, adaptive_options...)
    end
    if !isnothing(joint_basis_report)
        joint_basis_report[] = (; (k => v for (k, v) in pairs(result) if k ∉ (:q, :S))...)
    end
    if result.construction_status !== :computed
        if weighted_cur
            error("Weighted CUR basis construction failed: $(result.failure_reason)")
        elseif dual_region
            isnothing(result.S) || release_projection_storage!(result.S)
            error("Dual-region basis construction failed: $(result.failure_reason)")
        end
        error("Adaptive basis budget exhausted: $(result.failure_reason)")
    end
    if weighted_cur
        # Host-backed executors deploy the audited spatial bytes on their workers.
        q, basis = result.q, result.S
    else
        q_host = eltype(result.q) === Complex{T} ? result.q : Complex{T}.(result.q)
        q = host_master ? q_host : arrayType(q_host)
        target = host_master ? Array : arrayType
        if result.S isa PackedSpatialBasis
            stored = _packed_spatial_as_type(T, result.S)
            basis = stored.payload isa target ? stored : _packed_spatial_to_backend(stored, target)
        else
            stored = eltype(result.S) === Complex{T} ? result.S : Complex{T}.(result.S)
            basis = stored isa target ? stored : target(stored)
        end
    end
    shared_rank = result.rank
    shared_errors = region_weighted ? [result.mask_error, result.roi_error] : [sqrt(result.checks.a2[shared_rank])]
    return q, basis, shared_rank, shared_errors
end
