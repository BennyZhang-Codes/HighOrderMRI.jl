const _DUAL_REGION_FROZEN_TIERS = (
    (K=96, J=256, cap=64, extra=0),
    (K=192, J=512, cap=128, extra=32),
    (K=320, J=768, cap=208, extra=64),
    (K=512, J=1024, cap=320, extra=128),
)

"""Return frozen construction budgets followed by a bounded geometric extension."""
function _dual_region_tiers(; max_extra_tiers::Int=1, rank_max=nothing)
    max_extra_tiers >= 0 || throw(ArgumentError("max_extra_tiers must be nonnegative"))
    isnothing(rank_max) || (rank_max isa Integer && rank_max > 0) ||
        throw(ArgumentError("rank_max must be nothing or a positive integer"))
    tiers = NamedTuple[]
    for tier in _DUAL_REGION_FROZEN_TIERS
        push!(tiers, (; tier..., frozen=true))
    end
    for _ in 1:max_extra_tiers
        previous = last(tiers)
        # Checked integer arithmetic also rejects an unrepresentable requested
        # schedule before any factors or phase tiles are allocated.
        grow(n) = cld(Base.checked_mul(3, n), 2)
        push!(tiers, (K=grow(previous.K), J=grow(previous.J),
            cap=grow(previous.cap), extra=grow(previous.extra), frozen=false))
    end
    return [merge(tier, (cap=isnothing(rank_max) ? tier.cap : min(tier.cap, rank_max),))
        for tier in tiers]
end

_dual_region_host(a) = Array(a)
_dual_region_sync(::Array) = nothing
_dual_region_sync(::CuArray) = CUDA.synchronize()

function _dual_region_memory_budget(A; memory_fraction, max_memory_bytes, backend_cuda=A isa CuArray)
    host_available = Int(min(Sys.free_memory(), typemax(Int)))
    backend_available = backend_cuda ? Int(min(CUDA.free_memory(), typemax(Int))) : host_available
    host_budget = floor(Int, memory_fraction * host_available)
    backend_budget = floor(Int, memory_fraction * backend_available)
    if !isnothing(max_memory_bytes)
        host_budget = min(host_budget, max_memory_bytes)
        backend_budget = min(backend_budget, max_memory_bytes)
    end
    return (; host_available, backend_available, host_budget, backend_budget,
        memory_fraction, max_memory_bytes, backend=backend_cuda ? :cuda : :cpu)
end

function _dual_region_budget_failure(epsilon_H, memory, estimate;
    rank_max, max_extra_tiers, seed, stages=Dict{Symbol,Float64}(), elapsed_s=0.0,
    stage=:physical_geometry,
)
    attempts = [(tier=0, action=:memory_budget, stage, estimate, elapsed_s)]
    independence = (rows=true, voxels=true, training_row_count=0, training_voxel_count=0,
        retained_indices=false, training_rows=nothing, training_voxels=nothing,
        audit_rows=nothing, audit_voxels=nothing)
    return (; q=nothing, S=nothing, rank=0, construction_status=:budget_exhausted,
        empirical_status=:failed, certification_status=:not_requested,
        external_audit_status=:not_evaluated, failure_reason=:memory_budget,
        epsilon_H=Float64(epsilon_H), mask_error=NaN, roi_error=NaN,
        development_pass=false, independent_audit_pass=false,
        post_development=nothing, independent_errors=nothing,
        attempts, stages, memory, independence, deployment=nothing,
        selected_tier=0, selected_indices=nothing,
        error_metric=:dual_region_relative_frobenius,
        audit_scope=:two_disjoint_reserved_interior_time_and_spatial_panels,
        elapsed_s, seed, rank_max, max_extra_tiers)
end

function _dual_region_memory_estimate(A, P, tier, populations; chunk_size,
    spatial_bytes_per_entry=8, spatial_scale_block=0, deployment_rank=tier.cap, managed_projection=false)
    nt, nv = size(A, 1), size(P, 1)
    k, j, cap, extra = tier.K, tier.J, tier.cap, tier.extra
    width = min(k, cap) + extra
    ncal = min(populations.rows, 2min(8000, max(1536, 32cap)))
    ntrain = min(populations.rows, min(5120, max(1536, 16cap)))
    nlearn = min(populations.rows, max(1536, 12cap))
    nrot = populations.rotation_voxels
    nprobe = populations.probes
    # Estimates include live feature arrays and conservative simultaneous
    # ComplexF64 tiles/SVD workspaces, without constructing the full phase H.
    inputs = BigInt(sizeof(eltype(A))) * length(A) + BigInt(sizeof(eltype(P))) * length(P)
    training = inputs + 16BigInt(4ntrain*j + 4ntrain*k + 6j*j +
        6k*k + 4nlearn*width + 6width*width + 4nlearn*nrot + 3k*nprobe)
    qbytes = 8BigInt(nt)*deployment_rank
    sbytes = BigInt(spatial_bytes_per_entry)*nv*deployment_rank
    spatial_scale_block > 0 && (sbytes += 4BigInt(deployment_rank)*cld(nv, spatial_scale_block))
    deployment = deployment_rank == 0 ? inputs : inputs + 16BigInt(3min(chunk_size, nv)*ncal +
        3ncal*deployment_rank + min(chunk_size, nt)*max(width, j))
    # Development prefix screening holds truth and calibration phases for both
    # panels. Its temporal budgets have already been clipped to the split.
    screening = inputs + 16BigInt(4populations.panel_rows*populations.panel_voxels +
        4ncal*populations.panel_voxels + 4ncal*width)
    tobytes(n) = Int(min(n, typemax(Int)))
    # Sharded projection sizes its own per-device tiles and chooses residency
    # after the actual rank is known. Reserve only Q and its generation here.
    if managed_projection
        deployment = inputs + 16BigInt(min(chunk_size, nt))*max(width, j)
    end
    backend_peak = max(training, deployment, screening)
    host_peak = A isa CuArray ? inputs+qbytes+(managed_projection ? 0 : sbytes) : qbytes+sbytes+backend_peak
    return (; host_bytes=tobytes(host_peak), backend_bytes=tobytes(backend_peak),
        factor_bytes=tobytes(qbytes+sbytes), q_bytes=tobytes(qbytes),
        spatial_bytes=tobytes(sbytes), calibration_rows=ncal, dictionary_width=width,
        deployment_rank, spatial_scale_block)
end

function _dual_region_evaluate(A, P, model, ids, rank=size(model.rotation, 2))
    dictionary = _dual_region_dictionary(A, P, model.Jidx, model.L, model.U, ids)
    return ComplexF32.(dictionary * @view(model.rotation[:, 1:rank]))
end

function _dual_region_full_q(A, P, candidate; chunk_size)
    q = Matrix{ComplexF32}(undef, size(A, 1), candidate.rank)
    for first in 1:chunk_size:size(A, 1)
        rows = first:min(first+chunk_size-1, size(A, 1))
        q[rows, :] = _dual_region_host(_dual_region_evaluate(A, P, candidate, rows, candidate.rank))
    end
    return q
end

# Generate the same dictionary as _dual_region_evaluate, with reusable GPU tiles.
function _dual_region_full_q(A::CuMatrix, P::CuMatrix, candidate; chunk_size)
    tile_rows = min(chunk_size, size(A, 1))
    rank = candidate.rank
    parent_width = size(candidate.L, 2)
    nparent, nextra = length(candidate.Jidx), length(candidate.U)
    q = Matrix{ComplexF32}(undef, size(A, 1), rank)
    host_tile = Matrix{ComplexF32}(undef, tile_rows, rank)
    owned = CuMatrix[]
    function buffer(T, n, m)
        result = similar(A, T, n, m)
        push!(owned, result)
        return result
    end
    try
        sites = buffer(Float64, nparent, size(P, 2))
        extra_sites = buffer(Float64, nextra, size(P, 2))
        @views sites .= P[candidate.Jidx, :]
        isempty(candidate.U) || (@views extra_sites .= P[candidate.U, :])
        a = buffer(Float64, tile_rows, size(A, 2))
        θ = buffer(Float64, tile_rows, max(nparent, nextra))
        phase = buffer(ComplexF64, tile_rows, nparent)
        dictionary = buffer(ComplexF64, tile_rows, parent_width + nextra)
        projected = buffer(ComplexF64, tile_rows, rank)
        rounded = buffer(ComplexF32, tile_rows, rank)
        rotation = @view candidate.rotation[:, 1:rank]

        for start_row in 1:tile_rows:size(A, 1)
            rows = start_row:min(start_row + tile_rows - 1, size(A, 1))
            n = 1:length(rows)
            @views begin
                a[n, :] .= A[rows, :]
                angles = θ[n, 1:nparent]
                mul!(angles, a[n, :], transpose(sites))
                angles .*= 2π
                h = phase[n, :]
                h .= complex.(cos.(angles), sin.(angles))
                parent = dictionary[n, 1:parent_width]
                mul!(parent, h, candidate.L)
                # The parent is rounded to ComplexF32 before the FP64 rotation.
                parent .= ComplexF32.(parent)
                if nextra > 0
                    extra_angles = θ[n, 1:nextra]
                    mul!(extra_angles, a[n, :], transpose(extra_sites))
                    extra_angles .*= 2π
                    dictionary[n, parent_width+1:end] .= complex.(cos.(extra_angles), sin.(extra_angles))
                end
                mul!(projected[n, :], dictionary[n, :], rotation)
                rounded[n, :] .= projected[n, :]
                copyto!(host_tile, rounded)
                q[rows, :] .= host_tile[n, :]
            end
        end
    finally
        foreach(CUDA.unsafe_free!, owned)
    end
    return q
end

"""
    _dual_region_dense_spatial(P, Acal, co; chunk_size, memory_budget_bytes)

Deploy the rounded spatial factor for the positive phase convention
`H ≈ q*S'`. Alternative deployments must expose their actual stored/decoded
values through `spatial_block(ids)`; this callback is the audit boundary.
"""
function _dual_region_dense_spatial(P, Acal, co; chunk_size::Int, memory_budget_bytes::Int)
    nv, rank = size(P, 1), size(co, 2)
    required = 8BigInt(nv)*rank
    required <= memory_budget_bytes || throw(ArgumentError("dense spatial factor exceeds memory budget"))
    S = Matrix{ComplexF32}(undef, nv, rank)
    for first in 1:chunk_size:nv
        ids = first:min(first+chunk_size-1, nv)
        S[ids, :] = _dual_region_host(ComplexF32.(_dual_region_phase(-P[ids, :], Acal) * co))
    end
    return (; S, spatial_block=ids -> S[ids, :], diagnostics=(;
        storage=:dense, element_type=:ComplexF32, bytes=Int(required),
        projection_backend=P isa CuArray ? :cuda : :cpu))
end

function _dual_region_deploy(A, P, candidate; chunk_size, memory_budget_bytes, deploy_spatial)
    q = _dual_region_full_q(A, P, candidate; chunk_size)
    # Coefficients are fit to the deployed ComplexF32 Q, never the unrounded
    # dictionary. The same map generates every spatial column and audit panel.
    qcal = _dual_region_backend(A, q[candidate.cal, :])
    co = _dual_region_coefficient_map(qcal)
    spatial = deploy_spatial(P, A[candidate.cal, :], co; chunk_size, memory_budget_bytes)
    hasproperty(spatial, :S) && hasproperty(spatial, :spatial_block) ||
        throw(ArgumentError("spatial deployment must return S and spatial_block"))
    _dual_region_sync(A)
    return (; q, S=spatial.S, spatial_block=spatial.spatial_block,
        diagnostics=hasproperty(spatial, :diagnostics) ? spatial.diagnostics : (;))
end

function _dual_region_panel_error(A, P, deployed, panel, mass; chunk_size)
    rows, sites, nb, weights = panel
    nr = length(sites)-nb
    nb > 0 && nr > 0 || throw(ArgumentError("each dual-region panel requires background and ROI voxels"))
    s = ComplexF64.(_dual_region_backend(A, deployed.spatial_block(sites)))
    size(s) == (length(sites), size(deployed.q, 2)) || throw(DimensionMismatch("deployed spatial audit block"))
    background, roi = 0.0, 0.0
    host_weights = Float64.(_dual_region_host(weights))
    for first in 1:chunk_size:length(rows)
        at = first:min(first+chunk_size-1, length(rows))
        t = rows[at]
        q = ComplexF64.(_dual_region_backend(A, deployed.q[t, :]))
        residual = q * adjoint(s) - _dual_region_phase(A[t, :], P[sites, :])
        bg_mse = vec(_dual_region_host(sum(abs2, @view(residual[:, 1:nb]); dims=2)))
        roi_mse = vec(_dual_region_host(sum(abs2, @view(residual[:, nb+1:end]); dims=2)))
        background += dot(host_weights[at], bg_mse) / nb
        roi += dot(host_weights[at], roi_mse) / nr
    end
    global_error, roi_error = sqrt((1-mass)*background+mass*roi), sqrt(roi)
    all(isfinite, (global_error, roi_error)) || error("Nonfinite dual-region deployed residual")
    return (mask=global_error, roi=roi_error)
end

function _dual_region_panels(A, design, names)
    return [(rows=getproperty(design, Symbol(name, :_rows)),
        voxels=vcat(getproperty(design, Symbol(name, :_bg)), getproperty(design, Symbol(name, :_roi))),
        nb=length(getproperty(design, Symbol(name, :_bg))),
        weights=_dual_region_backend(A, Float64.(getproperty(design, Symbol(name, :_row_weights)))))
        for name in names]
end

function _dual_region_disjoint(design, phys, training_rows; retain_indices=false)
    sealed_rows = union(design.audit_rows, design.audit2_rows)
    sealed_voxels = union(design.audit_bg, design.audit_roi, design.audit2_bg, design.audit2_roi)
    development_rows = union(design.dev_rows, design.dev2_rows)
    development_voxels = union(design.dev_bg, design.dev_roi, design.dev2_bg, design.dev2_roi)
    rows_disjoint = isdisjoint(sealed_rows, training_rows) && isdisjoint(sealed_rows, development_rows)
    voxels_disjoint = isdisjoint(sealed_voxels, phys.reservoir) && isdisjoint(sealed_voxels, development_voxels)
    rows_disjoint && voxels_disjoint || error("Reserved dual-region audit populations overlap construction data")
    return (; rows=true, voxels=true,
        training_row_count=length(unique(training_rows)), training_voxel_count=length(phys.reservoir),
        retained_indices=retain_indices,
        training_rows=retain_indices ? sort!(collect(unique(training_rows))) : nothing,
        training_voxels=retain_indices ? phys.reservoir : nothing,
        audit_rows=retain_indices ? sealed_rows : nothing,
        audit_voxels=retain_indices ? sealed_voxels : nothing)
end

"""Internal array-level dual-region builder. All errors use fractional units."""
function _dual_region_build(A, P, roi, offsets;
    epsilon_H::Real, rank_max=nothing, max_extra_tiers::Int=1,
    memory_fraction::Real=0.7, max_memory_bytes=nothing, max_seconds::Real=1800.0,
    chunk_size::Int=4096, seed::Int=1234, verbose::Bool=false,
    deploy_spatial=_dual_region_dense_spatial, spatial_bytes_per_entry::Int=8,
    spatial_scale_block::Int=0, managed_projection::Bool=false,
    retain_indices::Bool=false,
)
    isfinite(epsilon_H) && 0 < epsilon_H < 1 || throw(ArgumentError("epsilon_H must lie in (0,1)"))
    isfinite(memory_fraction) && 0 < memory_fraction <= 1 || throw(ArgumentError("memory_fraction must lie in (0,1]"))
    isnothing(max_memory_bytes) || (max_memory_bytes isa Integer && max_memory_bytes > 0) ||
        throw(ArgumentError("max_memory_bytes must be nothing or a positive integer"))
    max_seconds > 0 && !isnan(max_seconds) || throw(ArgumentError("max_seconds must be positive"))
    chunk_size > 0 && spatial_bytes_per_entry > 0 && spatial_scale_block >= 0 ||
        throw(ArgumentError("chunk and storage budgets must be positive, with nonnegative scale block"))
    ndims(A) == ndims(P) == 2 && size(A, 2) == size(P, 2) || throw(DimensionMismatch("dual-region phase features"))
    size(A, 1) > 0 && size(P, 1) >= 10 || throw(ArgumentError("dual-region construction requires time rows and at least ten voxels"))
    (A isa Array && P isa Array) || (A isa CuArray && P isa CuArray) ||
        throw(ArgumentError("dual-region features must share the Array or CuArray backend"))
    all(isfinite, A) && all(isfinite, P) || throw(ArgumentError("dual-region phase features must be finite"))
    tiers = _dual_region_tiers(; max_extra_tiers, rank_max)
    length(offsets) >= 2 && first(offsets) == 1 && last(offsets) == size(A, 1)+1 && all(>(0), diff(offsets)) ||
        throw(ArgumentError("readout offsets must be positive 1-based intervals covering all time rows"))
    start = time_ns()
    elapsed() = (time_ns()-start)*1e-9
    stages = Dict{Symbol,Float64}()
    function measure(name, f)
        _dual_region_sync(A)
        t = time_ns()
        result = f()
        _dual_region_sync(A)
        stages[name] = get(stages, name, 0.0)+(time_ns()-t)*1e-9
        return result
    end
    memory = _dual_region_memory_budget(A; memory_fraction, max_memory_bytes)
    design = measure(:split, () -> _dual_region_split(size(P, 1), roi, offsets))
    names = (:dev, :dev2, :audit, :audit2)
    excluded_t = sort!(unique(vcat([getproperty(design, Symbol(name, :_rows)) for name in names]...)))
    excluded_v = sort!(unique(vcat([getproperty(design, Symbol(name, :_, group)) for name in names for group in (:bg, :roi)]...)))
    # Geometry is bounded but can still require hundreds of MB. Reject an
    # inadequate budget before its 192-by-reservoir physical phase is built.
    available_roi = length(roi)-sum(length(getproperty(design, Symbol(name, :_roi))) for name in names)
    available_bg = size(P, 1)-length(roi)-sum(length(getproperty(design, Symbol(name, :_bg))) for name in names)
    geometry_rows = min(192, size(A, 1)-length(excluded_t))
    geometry_voxels = min(16384, available_bg)+min(6000, available_roi)
    input_bytes = BigInt(sizeof(eltype(A)))*length(A)+BigInt(sizeof(eltype(P)))*length(P)
    geometry_bytes = Int(min(input_bytes+16BigInt(4geometry_rows*geometry_voxels+6geometry_rows^2), typemax(Int)))
    geometry_estimate = (host_bytes=A isa CuArray ? Int(min(input_bytes, typemax(Int))) : geometry_bytes,
        backend_bytes=geometry_bytes, geometry_rows, geometry_voxels)
    if geometry_estimate.host_bytes > memory.host_budget || geometry_estimate.backend_bytes > memory.backend_budget
        return _dual_region_budget_failure(epsilon_H, memory, geometry_estimate;
            rank_max, max_extra_tiers, seed, stages, elapsed_s=elapsed())
    end
    panels = _dual_region_panels(A, design, (:dev, :dev2))
    phys = measure(:physical_geometry, () -> _dual_region_physical_design(A, P, roi, offsets, excluded_v, excluded_t))
    isempty(phys.reservoir) && throw(ArgumentError("insufficient independent dual-region training voxels"))
    train_count = size(A, 1)-length(excluded_t)
    train_count > 0 || throw(ArgumentError("insufficient independent dual-region training rows"))
    mass = length(roi)/size(P, 1)
    populations = (rows=train_count, rotation_voxels=length(phys.rot[1]), probes=length(phys.probes[1]),
        panel_rows=maximum(length(panel[1]) for panel in panels),
        panel_voxels=maximum(length(panel[2]) for panel in panels))
    attempts = NamedTuple[]
    training_rows = vcat(phys.landmarks, phys.candidates)
    best = nothing
    deployed = nothing
    deployed_candidate = nothing
    post_development = nothing
    failure_reason = :tier_budget
    function rows(target, selection_seed; endpoints=true)
        selected = _dual_region_time_points(offsets, excluded_t, phys.arc,
            min(target, train_count), selection_seed+seed-1234; endpoints)
        append!(training_rows, selected)
        return selected
    end
    function deploy(candidate)
        host_bytes = memory.host_budget
        if managed_projection
            host_bytes -= Int(input_bytes) + sizeof(ComplexF32)*size(A,1)*candidate.rank
        end
        try
            host_bytes > 0 || throw(DualRegionProjectionBudgetError("no host budget remains for spatial projection"))
            return measure(:deployment, () -> _dual_region_deploy(A, P, candidate;
                chunk_size, memory_budget_bytes=host_bytes, deploy_spatial))
        catch err
            err isa DualRegionProjectionBudgetError || rethrow()
            push!(attempts, (tier=candidate.tier, action=:memory_budget, stage=:spatial_projection,
                message=sprint(showerror, err), elapsed_s=elapsed()))
            return nothing
        end
    end
    for (lev, scheduled) in enumerate(tiers)
        if elapsed() >= max_seconds
            failure_reason = :time_budget
            break
        end
        mathematical_rank = min(train_count, length(phys.reservoir), length(phys.pool), length(phys.candidates))
        cap = min(scheduled.cap, mathematical_rank)
        cap > 0 || throw(ArgumentError("dual-region sampling populations cannot support a nonzero rank"))
        tier = merge(scheduled, (K=min(scheduled.K, length(phys.candidates)),
            J=min(scheduled.J, length(phys.pool)), cap=cap,
            extra=min(scheduled.extra, max(0, mathematical_rank-cap))))
        # Search workspaces are admitted before fitting. Full-factor storage is
        # checked separately against the rank actually selected by development.
        estimate = _dual_region_memory_estimate(A, P, tier, populations;
            chunk_size, spatial_bytes_per_entry, spatial_scale_block, managed_projection, deployment_rank=0)
        if estimate.host_bytes > memory.host_budget || estimate.backend_bytes > memory.backend_budget
            push!(attempts, (; tier=lev, budgets=tier, action=:memory_budget,
                estimate, elapsed_s=elapsed()))
            failure_reason = :memory_budget
            break
        end
        tier_start = time_ns()
        verbose && @info "Dual-region construction tier" tier=lev K=tier.K J=tier.J cap=tier.cap
        I = measure(:adc_qr, () -> _dual_region_adc_qr(A, P, phys.probes, mass, phys.candidates, tier.K))
        T = rows(min(5120, max(1536, 16cap)), 420941)
        if lev == 2 && A isa CuArray
            # Collect discarded GPU temporaries before allocating the second-tier parent workspace.
            GC.gc(false)
        end
        J, L, detail = measure(:two_sided_parent,
            () -> _dual_region_parent(A, P, roi, I, T, phys.train, phys.pool, tier.J, cap))
        sub = rows(max(768, 6cap), 191213; endpoints=false)
        U = measure(:residual_enrichment, () -> _dual_region_extra_voxels(A, P, J, L, sub, phys.rot,
            tier.extra; reuse_outer_product=lev == 2))
        learn = rows(max(1536, 12cap), 191215; endpoints=false)
        if lev == 2 && A isa CuArray
            # Only the selected voxel indices are needed from residual enrichment.
            GC.gc(false)
        end
        rotation = measure(:weighted_rotation, () -> _dual_region_rotation(A, P, J, L, U, learn, phys.rot, cap, mass))
        size(rotation, 2) > 0 || error("Dual-region rotation has no resolved direction")
        model = (; K=length(I), J=length(J), tier=lev, budgets=tier, I, Jidx=J, L, U, rotation, T, learn, sub)
        qval = measure(:development_basis,
            () -> [ComplexF64.(_dual_region_evaluate(A, P, model, panel[1])) for panel in panels])
        calibration = NamedTuple[]
        selected = nothing
        ncal = min(8000, max(1536, 32cap))
        for iteration in 0:1
            cal = rows(ncal*(1+iteration), 420947)
            qc = measure(:calibration_basis, () -> ComplexF64.(_dual_region_evaluate(A, P, model, cal)))
            choice, grid, oracle = measure(:rank_screen,
                () -> _dual_region_screen(A, P, qc, qval, cal, panels, mass, epsilon_H, min(cap, size(rotation, 2))))
            candidate = (; model..., rank=choice.rank, cal, dev=choice)
            if isnothing(best) || choice.worst < best.dev.worst
                best = candidate
            end
            oracle_max = isnothing(oracle) ? NaN : maximum(maximum(error) for error in oracle)
            retry = !isnothing(oracle) && oracle_max < 0.82epsilon_H && last(grid).worst > 1.15oracle_max
            action = choice.worst < 0.82epsilon_H ? :deploy :
                iteration == 0 && retry && length(cal) < train_count ? :expand_calibration : :expand_dictionary
            push!(calibration, (; count=length(cal), best=choice, grid, ideal_errors=oracle, action))
            if action === :deploy
                selected = candidate
                break
            end
            action === :expand_calibration || break
        end
        record = (; tier=lev, budgets=tier, parent=detail, calibration,
            estimate, elapsed_s=(time_ns()-tier_start)*1e-9)
        if !isnothing(selected) || lev == length(tiers)
            candidate = isnothing(selected) ? best : selected
            deployment_estimate = _dual_region_memory_estimate(A, P, candidate.budgets, populations;
                chunk_size, spatial_bytes_per_entry, spatial_scale_block, managed_projection, deployment_rank=candidate.rank)
            if deployment_estimate.host_bytes > memory.host_budget || deployment_estimate.backend_bytes > memory.backend_budget
                push!(attempts, merge(record, (; action=:memory_budget, deployment_estimate)))
                failure_reason = :memory_budget
                break
            end
            isnothing(deployed) || _dual_region_projection_free_storage!(deployed.S)
            deployed = deploy(candidate)
            if isnothing(deployed)
                deployed_candidate = nothing
                post_development = nothing
                failure_reason = :memory_budget
                break
            end
            deployed_candidate = candidate
            post_development = measure(:post_deployment_development,
                () -> [_dual_region_panel_error(A, P, deployed, panel, mass; chunk_size) for panel in panels])
            development_pass = maximum(max(score.mask, score.roi) for score in post_development) < 0.82epsilon_H
            record = merge(record, (; deployed_rank=candidate.rank, deployed_tier=candidate.tier,
                post_development, development_pass))
            push!(attempts, record)
            if development_pass
                failure_reason = :none
                break
            end
            failure_reason = :development_failed
        else
            push!(attempts, record)
        end
    end
    # If a later resource check stopped expansion, preserve the best completed
    # candidate. The estimate must admit its real selected rank before deploy.
    if isnothing(deployed) && !isnothing(best) && !any(a -> get(a, :stage, nothing) === :spatial_projection, attempts)
        selected_tier = best.budgets
        estimate = _dual_region_memory_estimate(A, P, selected_tier,
            populations; chunk_size, spatial_bytes_per_entry, spatial_scale_block, managed_projection, deployment_rank=best.rank)
        if elapsed() < max_seconds && estimate.host_bytes <= memory.host_budget && estimate.backend_bytes <= memory.backend_budget
            deployed = deploy(best)
            if isnothing(deployed)
                failure_reason = :memory_budget
            else
                deployed_candidate = best
                post_development = measure(:post_deployment_development,
                    () -> [_dual_region_panel_error(A, P, deployed, panel, mass; chunk_size) for panel in panels])
            end
        end
    end
    independence = _dual_region_disjoint(design, phys, training_rows; retain_indices)
    development_pass = !isnothing(post_development) &&
        maximum(max(score.mask, score.roi) for score in post_development) < 0.82epsilon_H
    # The sealed panels are read once, after the final factors are frozen.
    # Their result cannot select ranks, expand budgets or trigger a retry.
    independent_errors = nothing
    audit_pass = false
    if development_pass
        audit_panels = _dual_region_panels(A, design, (:audit, :audit2))
        independent_errors = measure(:independent_audit,
            () -> [_dual_region_panel_error(A, P, deployed, panel, mass; chunk_size) for panel in audit_panels])
        audit_pass = maximum(max(score.mask, score.roi) for score in independent_errors) < epsilon_H
        failure_reason = audit_pass ? :none : :independent_audit_failed
    elseif failure_reason === :none
        failure_reason = :development_failed
    end
    mask_error = isnothing(independent_errors) ? NaN : maximum(score.mask for score in independent_errors)
    roi_error = isnothing(independent_errors) ? NaN : maximum(score.roi for score in independent_errors)
    return (; q=isnothing(deployed) ? nothing : deployed.q,
        S=isnothing(deployed) ? nothing : deployed.S,
        rank=isnothing(deployed_candidate) ? 0 : deployed_candidate.rank,
        construction_status=audit_pass ? :computed : development_pass ? :independent_audit_failed : :budget_exhausted,
        empirical_status=audit_pass ? :passed : :failed,
        certification_status=:not_requested,
        external_audit_status=isnothing(independent_errors) ? :not_evaluated : audit_pass ? :passed : :failed,
        failure_reason, epsilon_H=Float64(epsilon_H), mask_error, roi_error,
        development_pass, independent_audit_pass=audit_pass, post_development, independent_errors,
        attempts, stages, memory, independence,
        deployment=isnothing(deployed) ? nothing : deployed.diagnostics,
        selected_tier=isnothing(deployed_candidate) ? 0 : deployed_candidate.tier,
        selected_indices=isnothing(deployed_candidate) || !retain_indices ? nothing :
            (I=deployed_candidate.I, J=deployed_candidate.Jidx, calibration=deployed_candidate.cal,
             extra_spatial=deployed_candidate.U),
        error_metric=:dual_region_relative_frobenius,
        audit_scope=:two_disjoint_reserved_interior_time_and_spatial_panels,
        elapsed_s=elapsed(), seed, rank_max, max_extra_tiers)
end

"""
    joint_dual_region_spatial_basis(times, fieldmap, bf, kspha_err; epsilon_H,
        rank_max=nothing, arrayType=Array, gpus=[0], max_extra_tiers=1, kwargs...)

Construct a shared positive residual-phase factorization `H ≈ q*S'` using
weighted whole-mask and high-fieldmap ROI development errors. Two disjoint
reserved panels audit the actual deployed ComplexF32 factors only after all
selection is complete. Errors and `epsilon_H` are fractions. A passing sample
is empirical evidence and does not certify the full phase matrix or image.

The four frozen physical-dictionary tiers are followed by at most
`max_extra_tiers` resource-checked expansions. `rank_max=nothing` imposes no
user rank ceiling; an explicit positive cap is strict at every tier.
The default ROI is exactly `cld(nVox,100)` largest absolute fieldmap values,
with ties resolved by ascending masked voxel ordinal. At least five ROI and
five background sites are required; smaller inputs need explicit `roi_indices`.
"""
function joint_dual_region_spatial_basis(
    times::AbstractMatrix{T}, fieldmap::AbstractVector{T},
    bf::AbstractMatrix{T}, kspha_err::AbstractArray{T,3};
    epsilon_H::Real, rank_max=nothing, arrayType::Type{<:AbstractArray}=Array,
    gpus::Vector{Int}=[0], roi_indices=nothing, spatial_storage::Symbol=:dense,
    host_master::Bool=false, kwargs...,
) where T<:AbstractFloat
    isfinite(epsilon_H) && 0 < epsilon_H < 1 || throw(ArgumentError("epsilon_H must lie in (0,1)"))
    _dual_region_tiers(; rank_max, max_extra_tiers=get(kwargs, :max_extra_tiers, 1))
    T in (Float32, Float64) || throw(ArgumentError("dual-region construction requires Float32 or Float64 inputs"))
    arrayType in (Array, CuArray) || throw(ArgumentError("dual-region construction supports Array or CuArray"))
    spatial_storage in (:dense, :packed24) || throw(ArgumentError("spatial_storage must be :dense or :packed24"))
    nSam, nDyn = size(times)
    nSam > 0 && nDyn > 0 || throw(ArgumentError("dual-region construction requires nonempty readouts"))
    nv = length(fieldmap)
    nv >= 10 || throw(ArgumentError("dual-region construction requires at least ten masked voxels"))
    size(bf, 1) == nv || throw(DimensionMismatch("bf rows must match fieldmap length"))
    size(kspha_err) == (size(bf, 2), nSam, nDyn) || throw(DimensionMismatch("residual coefficient layout"))
    roi = isnothing(roi_indices) ? sort!(sortperm(abs.(Array(fieldmap)); rev=true)[1:cld(nv, 100)]) : sort!(Int.(collect(roi_indices)))
    length(roi) >= 5 && nv-length(roi) >= 5 && length(unique(roi)) == length(roi) && all(v -> 1 <= v <= nv, roi) ||
        throw(ArgumentError("ROI must contain unique masked voxel ordinals with at least five ROI and five background sites"))
    if arrayType === CuArray
        !isempty(gpus) && allunique(gpus) && all(>=(0), gpus) ||
            throw(ArgumentError("gpus must contain distinct, nonnegative device IDs"))
        CUDA.device!(first(gpus))
    end
    # Avoid both the full feature copies and host-to-device transfer when even
    # the feature representation alone cannot fit the requested budget.
    memory_fraction = get(kwargs, :memory_fraction, 0.7)
    max_memory_bytes = get(kwargs, :max_memory_bytes, nothing)
    isfinite(memory_fraction) && 0 < memory_fraction <= 1 || throw(ArgumentError("memory_fraction must lie in (0,1]"))
    isnothing(max_memory_bytes) || (max_memory_bytes isa Integer && max_memory_bytes > 0) ||
        throw(ArgumentError("max_memory_bytes must be nothing or a positive integer"))
    memory = _dual_region_memory_budget(nothing; memory_fraction, max_memory_bytes,
        backend_cuda=arrayType === CuArray)
    input_bytes = Int(min(BigInt(sizeof(T))*(length(times)+length(kspha_err)+length(fieldmap)+length(bf)), typemax(Int)))
    if input_bytes > memory.host_budget || input_bytes > memory.backend_budget
        return _dual_region_budget_failure(epsilon_H, memory,
            (host_bytes=input_bytes, backend_bytes=input_bytes);
            rank_max, max_extra_tiers=get(kwargs, :max_extra_tiers, 1),
            seed=get(kwargs, :seed, 1234), stage=:phase_features)
    end
    A, P = joint_phase_matrices(times, fieldmap, bf, kspha_err)
    arrayType === CuArray && ((A, P) = (CuArray(A), CuArray(P)))
    offsets = collect(1:nSam:nSam*nDyn+1)
    packed = spatial_storage === :packed24
    sharded = arrayType === CuArray && length(gpus) > 1
    project = if sharded
        # Rank-sharded CG uses host masters; other CG backends keep factors on
        # the primary GPU. Leave room there for the final temporal factor.
        function (P, Acal, co; chunk_size, memory_budget_bytes)
            primary_budget = min(floor(Int, memory_fraction * CUDA.free_memory()),
                something(max_memory_bytes, typemax(Int)))
            qbytes = sizeof(Complex{T})*size(A, 1)*size(co, 2)
            _dual_region_parallel_spatial(P, Acal, co; gpus, storage=spatial_storage,
                assembly=host_master ? :host : :auto, chunk_size, memory_budget_bytes,
                memory_fraction, device_memory_bytes=max_memory_bytes,
                primary_memory_bytes=max(0, primary_budget - (host_master ? 0 : qbytes)))
        end
    else
        packed ? _dual_region_packed_spatial : _dual_region_dense_spatial
    end
    return _dual_region_build(A, P, roi, offsets; epsilon_H, rank_max,
        managed_projection=sharded, deploy_spatial=project,
        spatial_bytes_per_entry=packed ? 6 : 8, spatial_scale_block=packed ? 32 : 0, kwargs...)
end
