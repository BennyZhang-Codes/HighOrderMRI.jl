const _WEIGHTED_CUR_OPTIONS = (
    :time_samples, :space_samples, :roi_fraction, :roi_weight, :roi_indices,
    :fixed_rank, :spatial_storage, :memory_fraction, :max_memory_bytes,
    :max_seconds, :retain_indices,
)
const _WEIGHTED_CUR_CALIBRATION_RTOL = 8eps(Float32)

struct WeightedCURTimeLimit <: Exception end

function _weighted_cur_time_failure(err)
    err isa WeightedCURTimeLimit && return true
    err isa CompositeException && return !isempty(err.exceptions) && all(_weighted_cur_time_failure, err.exceptions)
    if err isa TaskFailedException
        trace = current_exceptions(err.task)
        return !isempty(trace) && _weighted_cur_time_failure(last(trace).exception)
    end
    return false
end

function _weighted_cur_memory(gpus; memory_fraction, max_memory_bytes)
    budget() = projection_memory_budget(nothing; memory_fraction, max_memory_bytes,
        backend_cuda=!isempty(gpus))
    return isempty(gpus) ? budget() : CUDA.device!(budget, first(gpus))
end

function _weighted_cur_validate(epsilon_H, rank_max, fixed_rank, spatial_storage, memory_fraction,
    max_memory_bytes, max_seconds, chunk_size)
    isfinite(epsilon_H) && 0 < epsilon_H < 1 ||
        throw(ArgumentError("epsilon_H must lie in (0,1)"))
    rank_max isa Int && rank_max > 0 || throw(ArgumentError("shared_rank_max must be positive"))
    isnothing(fixed_rank) || (fixed_rank isa Int && 0 < fixed_rank <= rank_max) ||
        throw(ArgumentError("fixed_rank must be a positive integer at most shared_rank_max"))
    spatial_storage in (:dense, :packed24) || throw(ArgumentError("spatial_storage must be :dense or :packed24"))
    isfinite(memory_fraction) && 0 < memory_fraction <= 1 ||
        throw(ArgumentError("memory_fraction must lie in (0,1]"))
    isnothing(max_memory_bytes) || (max_memory_bytes isa Int && max_memory_bytes > 0) ||
        throw(ArgumentError("max_memory_bytes must be nothing or a positive integer"))
    isfinite(max_seconds) && max_seconds > 0 || throw(ArgumentError("max_seconds must be positive and finite"))
    chunk_size > 0 || throw(ArgumentError("rsvd_chunk must be positive"))
    return nothing
end

function _weighted_cur_measure!(f, stages, stage, check_budget)
    check_budget()
    start = time_ns()
    try
        result = f()
        check_budget()
        return result
    finally
        stages[stage] = get(stages, stage, 0.0) + (time_ns() - start) * 1e-9
    end
end

"""
    _weighted_cur_full_q(A, Pj, L; gpus, chunk_size, memory_budget_bytes, ...)

Compute `Q = ComplexF32.(H[:, J] * L)` in ADC order, where `J` indexes
the sampled voxels. For `A[nPoint, d]`, `Pj[nSite, d]` and `L[nSite, R]`,
form and project the phase blocks in double precision. Fit the spatial
coefficients using calibration rows of the rounded `nPoint × R` matrix,
before applying the encoding corrections.
"""
function _weighted_cur_full_q(
    A                   :: AbstractMatrix,
    Pj                  :: AbstractMatrix,
    L                   :: AbstractMatrix;
    gpus                :: AbstractVector{<:Integer} = Int[],
    chunk_size          :: Int  = 4096,
    memory_budget_bytes :: Int  = typemax(Int),
    memory_fraction     :: Real = 0.7,
    device_memory_bytes         = nothing,
    resident_shards     :: Bool = false,
    check_budget                = nothing,
    )
    size(A, 2) == size(Pj, 2) && size(Pj, 1) == size(L, 1) ||
        throw(DimensionMismatch("Weighted CUR temporal projection dimensions"))
    size(A, 1) > 0 && size(Pj, 1) > 0 && size(L, 2) > 0 ||
        throw(ArgumentError("Weighted CUR temporal projection requires samples, a dictionary and rank"))
    isnothing(check_budget) || check_budget()
    dictionary_bytes = 8BigInt(length(Pj))
    dictionary_bytes < memory_budget_bytes ||
        throw(ProjectionBudgetError("Weighted CUR temporal dictionary exceeds the host byte budget"))
    # The shared projector applies a negative phase. Negating the small
    # calibration dictionary makes it evaluate the positive temporal phase.
    negative_dictionary = .-Float64.(Pj)
    result = project_factors(A, negative_dictionary, L;
        gpus, storage=:dense, assembly=:host, chunk_size, memory_fraction,
        memory_budget_bytes=memory_budget_bytes-Int(dictionary_bytes), device_memory_bytes,
        check_budget, reuse_dense_workspace=true, resident_shards)
    diagnostics = merge(result.diagnostics, (;
        host_peak_estimate=result.diagnostics.host_peak_estimate+Int(dictionary_bytes),
        dictionary_bytes=Int(dictionary_bytes), phase_entries=BigInt(size(A, 1))*size(Pj, 1)))
    return (; q=result.S, diagnostics)
end

function _weighted_cur_development(A, P, sample, Pj, panels)
    Acal = A[sample.t, :]
    return map(panels) do panel
        Apanel, Ppanel = A[panel.rows, :], P[panel.voxels, :]
        return (; panel, truth=lowrank_phase(Apanel, Ppanel),
            columns=lowrank_phase(Apanel, Pj), rows=lowrank_phase(Acal, Ppanel),
            squared=Vector{Float64}(undef, length(panel.rows)*length(panel.voxels)))
    end
end

function _weighted_cur_development_error(cache, L, co, mass)
    return map(cache) do c
        q = ComplexF32.(c.columns * L)
        s = ComplexF32.(adjoint(c.rows) * co)
        prediction = ComplexF64.(q) * adjoint(ComplexF64.(s))
        mask, roi = phase_prediction_error!(c.squared, prediction, c.truth, c.panel, mass)
        return (; mask, roi)
    end
end

function _weighted_cur_phase_check(A, P, deployed, panels, mass, chunk_size, check_budget)
    return map(panels) do panel
        check_budget()
        return phase_panel_error(A, P, deployed, panel, mass; chunk_size)
    end
end

function _weighted_cur_report(; q=nothing, S=nothing, rank=0, failure_reason=nothing,
    epsilon_H, seed, rank_max, fixed_rank, memory, stages, elapsed_s, attempts=NamedTuple[],
    sample=nothing, design=nothing, retain_indices=false, resolved_rank=0,
    fit_condition=nothing, development_errors=nothing, independent_errors=nothing,
    local_errors=nothing, deployment=nothing, development_pass=false, independent_audit_pass=false,
    calibration_rounding_difference=nothing, requested_time_samples, requested_space_samples)
    success = isnothing(failure_reason)
    budget = failure_reason in (:memory_budget, :time_budget)
    selected_indices = !retain_indices || isnothing(sample) ? nothing :
        (; sample.t, sample.j, sample.wt, sample.wv, development=design.development,
            audit=design.audit, local_panels=design.local_panels)
    return (; q, S, rank, policy=:weighted_cur,
        construction_status=success ? :computed : (budget ? :budget_exhausted : :not_computed),
        empirical_status=independent_audit_pass ? :passed :
            (isnothing(independent_errors) ? :not_evaluated : :failed),
        certification_status=:not_requested, external_audit_status=:not_requested,
        failure_reason, epsilon_H=Float64(epsilon_H), seed, rank_max, fixed_rank,
        time_samples=isnothing(sample) ? 0 : length(sample.t),
        space_samples=isnothing(sample) ? 0 : length(sample.j),
        requested_time_samples, requested_space_samples, resolved_rank, fit_condition,
        mask_error=isnothing(independent_errors) ? NaN : maximum(e -> e.mask, independent_errors),
        roi_error=isnothing(independent_errors) ? NaN : maximum(e -> e.roi, independent_errors),
        error_metric=:dual_region_relative_frobenius,
        audit_scope=:reserved_time_and_spatial_bulk_with_operational_local_diagnostics,
        development_pass, independent_audit_pass, development_errors, independent_errors,
        local_errors, attempts, stages, memory, elapsed_s, deployment, selected_indices,
        calibration_rounding_difference, calibration_rounding_rtol=_WEIGHTED_CUR_CALIBRATION_RTOL,
        independence=isnothing(design) ? nothing : design.independence)
end

"""Build and audit residual phase factors using the rounded, weighted CUR fit."""
function _weighted_cur_build(A::Matrix{Float32}, P::Matrix{Float32}, roi, offsets;
    epsilon_H::Real, rank_max::Int=128, fixed_rank=nothing,
    time_samples::Int=1024, space_samples::Int=512, roi_weight::Real=0.25,
    spatial_storage::Symbol=:dense, memory_fraction::Real=0.7, max_memory_bytes=nothing,
    max_seconds::Real=1800.0, retain_indices::Bool=false, seed::Int=1234,
    chunk_size::Int=4096, gpus::Vector{Int}=Int[], host_master::Bool=false,
    samples=nothing, panels=nothing, resident_host_bytes::Integer=0,
    memory=nothing, pipeline_packed::Bool=false, resident_shards::Bool=false,
    started=time_ns(), stages=Dict{Symbol,Float64}(),
)
    _weighted_cur_validate(epsilon_H, rank_max, fixed_rank, spatial_storage, memory_fraction,
        max_memory_bytes, max_seconds, chunk_size)
    size(A, 2) == size(P, 2) || throw(DimensionMismatch("W-CUR phase feature dimensions differ"))
    nt, nv = size(A, 1), size(P, 1)
    time_samples > 0 && space_samples > 0 || throw(ArgumentError("W-CUR dictionary sizes must be positive"))
    isfinite(roi_weight) && roi_weight >= 0 || throw(ArgumentError("roi_weight must be finite and nonnegative"))
    allunique(gpus) && all(>=(0), gpus) || throw(ArgumentError("W-CUR projection GPU IDs must be distinct and nonnegative"))
    memory = isnothing(memory) ? _weighted_cur_memory(gpus; memory_fraction, max_memory_bytes) : memory
    elapsed() = (time_ns() - started) * 1e-9
    check_budget() = elapsed() < max_seconds ? nothing : throw(WeightedCURTimeLimit())
    measure(f, stage) = _weighted_cur_measure!(f, stages, stage, check_budget)

    sample = design = q = S = development_errors = independent_errors = local_errors = deployment = nothing
    rank = resolved_rank = 0
    fit_condition = calibration_rounding_difference = nothing
    development_pass = independent_audit_pass = completed = false
    attempts = NamedTuple[]
    geometry_bytes = BigInt(sizeof(A)) + sizeof(P) + resident_host_bytes
    geometry_bytes <= memory.host_budget || return _weighted_cur_report(;
        failure_reason=:memory_budget, epsilon_H, seed, rank_max, fixed_rank, memory,
        stages, elapsed_s=elapsed(), requested_time_samples=time_samples, requested_space_samples=space_samples)
    memory_report = merge(memory, (; geometry_bytes=Int(geometry_bytes), max_seconds))
    function report(failure_reason=nothing)
        return _weighted_cur_report(; q=completed ? q : nothing, S=completed ? S : nothing,
            rank, failure_reason, epsilon_H, seed, rank_max, fixed_rank, memory=memory_report,
            stages, elapsed_s=elapsed(), attempts, sample, design, retain_indices, resolved_rank,
            fit_condition, development_errors, independent_errors, local_errors, deployment,
            development_pass, independent_audit_pass, calibration_rounding_difference,
            requested_time_samples=time_samples, requested_space_samples=space_samples)
    end

    try
        measure(:feature_validation) do
            all(isfinite, A) && all(isfinite, P) || throw(ArgumentError("W-CUR physical features must be finite"))
        end
        design = measure(:split) do
            _weighted_cur_panels(nt, nv, roi, offsets; seed, panels)
        end
        sample = measure(:sampling) do
            _weighted_cur_samples(nt, nv, roi; time_samples, space_samples, roi_weight, seed, samples,
                blocked_rows=design.blocked_rows, blocked_voxels=design.blocked_voxels)
        end
        m, k = length(sample.t), length(sample.j)
        # Phase and SVD work are finite and bounded by the dictionary/audit sizes.
        training_peak = geometry_bytes + 16BigInt(6)*m*k + 16BigInt(2)*min(m,k)^2
        nrow, nsite = length(design.development.rows), length(design.development.voxels)
        panel_entries = BigInt(nrow)*(k + 3BigInt(nsite)) + BigInt(m)*nsite
        training_peak += 16panel_entries
        memory_report = merge(memory_report,
            (; training_peak_bytes=Int(min(training_peak, typemax(Int)))))
        training_peak <= memory.host_budget || return report(:memory_budget)
        Pj = P[sample.j, :]
        cross_phase = measure(:cross_phase) do
            lowrank_phase(A[sample.t, :], Pj)
        end
        cross = measure(:cross_svd) do
            _weighted_cur_cross_svd(cross_phase, sample.wt, sample.wv)
        end
        resolved_rank = cross.resolved_rank
        cap = min(rank_max, resolved_rank, m, k)
        cap > 0 && (isnothing(fixed_rank) || fixed_rank <= cap) || return report(:rank_unavailable)
        mass = length(roi) / nv
        chosen_map, q_cal_selected = measure(:development) do
            cache = _weighted_cur_development(A, P, sample, Pj, (design.development,))
            ranks = isnothing(fixed_rank) ? (1:cap) : (fixed_rank:fixed_rank)
            for trial in ranks
                check_budget()
                L = _weighted_cur_time_map(cross, trial)
                q_cal = ComplexF32.(cross_phase * L)
                co = _weighted_cur_fit_map(q_cal, sample.wt)
                if isnothing(co.map)
                    push!(attempts, (; rank=trial, condition=co.info.condition, errors=nothing,
                        passed=false, reason=:calibration_rank))
                    continue
                end
                estimates = _weighted_cur_development_error(cache, L, co.map, mass)
                passed = all(e -> max(e.mask, e.roi) <= epsilon_H, estimates)
                push!(attempts, (; rank=trial, condition=co.info.condition, errors=estimates,
                    passed, reason=passed ? nothing : :development_tolerance))
                if passed
                    rank, fit_condition, development_errors = trial, co.info.condition, estimates
                    return L, q_cal
                end
                fit_condition, development_errors = co.info.condition, estimates
            end
            return nothing, nothing
        end
        isnothing(chosen_map) && return report(isnothing(development_errors) ? :calibration_rank : :development_tolerance)
        development_pass = true

        q_bytes = 8BigInt(nt)*rank
        spatial_bytes = projection_storage_bytes(nv, rank, spatial_storage)
        host_spatial_bytes = isempty(gpus) || host_master ? spatial_bytes : 0
        deployment_peak = geometry_bytes + q_bytes + host_spatial_bytes +
            16BigInt(6)*m*rank + 8BigInt(2)*m*size(A, 2)
        memory_report = merge(memory_report, (; q_bytes=Int(min(q_bytes, typemax(Int))), spatial_bytes,
            deployment_peak_bytes=Int(min(deployment_peak, typemax(Int)))))
        deployment_peak < memory.host_budget || return report(:memory_budget)
        isempty(gpus) || host_master || q_bytes + spatial_bytes < memory.backend_budget ||
            return report(:memory_budget)

        q_projected = measure(:temporal_projection) do
            _weighted_cur_full_q(A, Pj, chosen_map; gpus, chunk_size,
                memory_budget_bytes=memory.host_budget-Int(geometry_bytes),
                memory_fraction, device_memory_bytes=max_memory_bytes, check_budget, resident_shards)
        end
        q = q_projected.q
        co = measure(:rounded_calibration) do
            q_cal = q[sample.t, :]
            calibration_rounding_difference = norm(q_cal - q_cal_selected) / max(norm(q_cal), eps(Float32))
            return _weighted_cur_fit_map(q_cal, sample.wt)
        end
        calibration_rounding_difference <= _WEIGHTED_CUR_CALIBRATION_RTOL ||
            return report(:calibration_rounding_mismatch)
        fit_condition = co.info.condition
        isnothing(co.map) && return report(:calibration_rank)
        # Capture ownership before checking the deadline after the last tile.
        projected = measure(:spatial_projection) do
            factor = project_factors(P, A[sample.t, :], co.map;
                gpus, storage=spatial_storage, chunk_size,
                memory_budget_bytes=memory.host_budget-Int(geometry_bytes+q_bytes),
                memory_fraction, device_memory_bytes=max_memory_bytes,
                primary_memory_bytes=isempty(gpus) || host_master ? nothing : memory.backend_budget-Int(q_bytes),
                assembly=isempty(gpus) || host_master ? :host : :primary,
                check_budget, reuse_dense_workspace=true, pipeline_packed, resident_shards)
            S = factor.S
            return factor
        end
        deployment = (; temporal=q_projected.diagnostics, spatial=projected.diagnostics)
        deployed = (; q, projected.spatial_block)
        audit_tiles = max(1, min(chunk_size, 512))
        independent_errors = measure(:independent_audit) do
            _weighted_cur_phase_check(A, P, deployed, (design.audit,), mass, audit_tiles, check_budget)
        end
        independent_audit_pass = all(e -> max(e.mask, e.roi) <= epsilon_H, independent_errors)
        local_errors = measure(:local_diagnostics) do
            trained = Set(sample.t)
            developed = Set(design.development.rows)
            return map(design.local_panels) do panel
                check_budget()
                isnothing(panel) && return nothing
                errors = phase_panel_error(A, P, deployed, panel, mass; chunk_size=audit_tiles)
                return (; errors..., time_samples=length(panel.rows), voxel_samples=length(panel.voxels),
                    training_adc_overlap=count(in(trained), panel.rows),
                    development_adc_overlap=count(in(developed), panel.rows))
            end
        end
        independent_audit_pass || return report(:independent_tolerance)
        completed = true
        return report()
    catch err
        _weighted_cur_time_failure(err) && return report(:time_budget)
        err isa ProjectionBudgetError && return report(:memory_budget)
        rethrow()
    finally
        if !completed && !isnothing(S)
            release_projection_storage!(S)
        end
    end
end

function joint_weighted_cur_spatial_basis(times::AbstractMatrix{T}, fieldmap::AbstractVector{T},
    bf::AbstractMatrix{T}, kspha_err::AbstractArray{T,3}; kwargs...,
) where {T<:AbstractFloat}
    size(bf, 1) == length(fieldmap) || throw(DimensionMismatch("fieldmap and basis features differ"))
    size(kspha_err) == (size(bf, 2), size(times)...) || throw(DimensionMismatch("residual coefficient layout"))
    input_bytes = BigInt(sizeof(times)) + sizeof(fieldmap) + sizeof(bf) + sizeof(kspha_err)
    return _weighted_cur_from_features(times, input_bytes; kwargs...) do
        lowrank_phase_matrices(times, fieldmap, bf, kspha_err)
    end
end

# Both input layouts use the same budget check, ROI definition and weighted fit.
function _weighted_cur_from_features(features, times::AbstractMatrix{T}, input_bytes;
    epsilon_H::Real, arrayType::Type{<:AbstractArray}=Array, gpus::Vector{Int}=[0],
    host_master::Bool=false, rank_max::Int=128, seed::Int=1234, chunk_size::Int=4096,
    time_samples::Int=1024, space_samples::Int=512, roi_fraction::Real=0.01,
    roi_indices=nothing, fixed_rank=nothing, spatial_storage::Symbol=:dense,
    memory_fraction::Real=0.7, max_memory_bytes=nothing, max_seconds::Real=1800.0,
    resident_host_bytes::Integer=0, host_budget_snapshot=nothing, kwargs...,
) where {T<:AbstractFloat}
    T === Float32 || throw(ArgumentError("weighted CUR construction requires Float32 physical inputs"))
    arrayType in (Array, CuArray) || throw(ArgumentError("weighted CUR construction supports Array or CuArray"))
    _weighted_cur_validate(epsilon_H, rank_max, fixed_rank, spatial_storage, memory_fraction,
        max_memory_bytes, max_seconds, chunk_size)
    time_samples > 0 && space_samples > 0 || throw(ArgumentError("W-CUR dictionary sizes must be positive"))
    started = time_ns()
    projection_devices = arrayType === CuArray ? gpus : Int[]
    (arrayType !== CuArray || !isempty(gpus)) && allunique(projection_devices) && all(>=(0), projection_devices) ||
        throw(ArgumentError("W-CUR CUDA projection requires distinct, nonnegative GPU IDs"))
    memory = _weighted_cur_memory(projection_devices; memory_fraction, max_memory_bytes)
    if !isnothing(host_budget_snapshot)
        # Early pinning runs concurrently. Charge those buffers once, against
        # the host budget observed before the allocation task started.
        (; host_available, host_budget) = host_budget_snapshot
        memory = merge(memory, (; host_available, host_budget))
    end
    2input_bytes + resident_host_bytes <= memory.host_budget || return _weighted_cur_report(;
        failure_reason=:memory_budget, epsilon_H, seed, rank_max, fixed_rank, memory,
        stages=Dict{Symbol,Float64}(), elapsed_s=(time_ns()-started)*1e-9,
        requested_time_samples=time_samples, requested_space_samples=space_samples)
    nt, nreadouts = size(times)
    nt > 0 && nreadouts > 0 || throw(ArgumentError("W-CUR requires nonempty readouts"))
    A, P = features()
    roi = isnothing(roi_indices) ? _weighted_cur_roi(view(P, :, 1), roi_fraction) : roi_indices
    offsets = collect(1:nt:nt*nreadouts+1)
    stages = Dict(:phase_features => (time_ns()-started)*1e-9)
    return _weighted_cur_build(A, P, roi, offsets; epsilon_H, gpus=projection_devices, host_master,
        rank_max, seed, chunk_size, time_samples, space_samples, fixed_rank, spatial_storage,
        memory_fraction, max_memory_bytes, max_seconds, resident_host_bytes, memory, started, stages, kwargs...)
end
