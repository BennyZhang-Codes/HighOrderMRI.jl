"""
    lowrank_inputs(grid, kspha, times, k_nominal, mask, csm, fieldmap,
                   residual_term_range; recon_terms, concomitant)

Prepare the host arrays in the linear order of the nonzero mask entries.
The coil maps have size `(nVox, nCha)` and the field map has `nVox` values
in Hz. The columns of `times_host` contain ADC times in seconds, one
readout per column.

Split the residual terms into `bf_err_host[nVox, nErr]` and
`kspha_err_host[nErr, nSam, nDyn]`, including any concomitant terms.
The off-resonance term is kept separate. `basis_bytes` counts the full
spherical harmonic table used during setup.
"""
function lowrank_inputs(
    grid :: Grid{T},
    kspha,
    times,
    k_nominal,
    mask,
    csm,
    fieldmap,
    residual_term_range;
    recon_terms,
    concomitant,
    ) where T
    nTerm, nSam, nDyn = size(kspha)
    nCha = size(csm)[end]
    mask_host = vec(mask)   # [nX*nY*nZ]
    kspha = prep_kspha(kspha, k_nominal, nTerm; recon_terms=recon_terms)

    csm_host = Matrix{Complex{T}}(reshape(csm, :, nCha)[mask_host .!= 0, :])   # [nVox, nCha]
    fieldmap_host = Vector{T}(vec(fieldmap)[mask_host .!= 0])                  # [nVox]
    bf_host = Matrix{T}(basisfunc_spha(
        grid.x[mask_host .!= 0],
        grid.y[mask_host .!= 0],
        grid.z[mask_host .!= 0],
        collect(1:nTerm),
    ))  # [nVox, nTerm]
    times_host = Matrix{T}(times)
    mask_idx_host = Int32.(findall(mask_host .!= 0))

    if nTerm >= 5
        kspha_err_host = Array{T,3}(kspha[residual_term_range, :, :])
        bf_err_host = Matrix{T}(bf_host[:, residual_term_range])
    else
        kspha_err_host = zeros(T, 1, nSam, nDyn)
        bf_err_host = zeros(T, length(fieldmap_host), 1)
    end
    @assert size(kspha_err_host, 1) == size(bf_err_host, 2)
    bf_err_host, kspha_err_host = prep_concomitant(bf_err_host, kspha_err_host, grid, mask_host; concomitant)
    return (; kspha, csm_host, fieldmap_host, times_host, mask_idx_host,
        bf_err_host, kspha_err_host, basis_bytes=sizeof(bf_host))
end

"""
    setup_lowrank_operator(grid, q, basis, csm_host, mask_idx_host, kspha, geometry; kwargs...)

Build the `(nSam*nDyn*nCha, prod(grid.matrixSize))` encoding operator.
For a shared rank `R`, `q` has size `(nSam*nDyn, R)` and the spatial basis
has size `(nVox, R)`. Per-readout factors use `L_rank` columns of `q`
and a separate spatial block for each readout.

Pass the residual phase factors. Setup scales each temporal row by
`cis(2π * (k₀[t] + δ[t])) / sqrt(nVox)`, where `δ` is the grid centre
correction in cycles, or zero when disabled. This can overwrite `q`.
Call `close(op)` when the operator and its normal operator are no longer in use.
"""
function setup_lowrank_operator(
    grid :: Grid{T},
    q,
    basis,
    csm_host,
    mask_idx_host,
    kspha,
    geometry;
    arrayType,
    gpus,
    basis_layout,
    L_rank,
    shared_rank,
    shared_errors,
    per_readout_storage,
    per_readout_cache_size,
    nfft_center_correction,
    normal_distribution,
    normal_method,
    normal_options,
    normal_coil_batch_size,
    normal_sample_batch_size,
    host_master,
    local_channels,
    weighted_cur,
    joint_basis_report,
    verbose,
    ) where T
    (; nfft_term_range, MatrixSize, voxel_spacing) = geometry
    nSam, nDyn = size(kspha, 2), size(kspha, 3)
    nVox, nCha = size(csm_host)
    nRow, nCol = nSam * nCha * nDyn, prod(grid.matrixSize)
    is_gpu = arrayType == CuArray
    primary_gpu = first(gpus)
    caller_device = weighted_cur && is_gpu ? CUDA.device() : nothing
    csm = mask_idx = zeroth_correction = center_correction = nothing
    owned_workspace = weighted_cur && is_gpu ? CuVector{Complex{T}}[] : nothing
    try
        if is_gpu CUDA.device!(primary_gpu) end
        if weighted_cur && is_gpu && !host_master
            q = CuArray(q)
        end
        csm = host_master ? csm_host : arrayType(csm_host)
        mask_idx = host_master ? mask_idx_host : arrayType(mask_idx_host)

        if verbose && basis_layout === :shared
            @info("Shared spatial basis complete", rank=shared_rank, max_error=maximum(shared_errors), mean_error=sum(shared_errors) / length(shared_errors))
            @info("Global temporal basis ready", shared_rank=shared_rank, nPoint=nSam * nDyn, size=size(q))
        elseif verbose
            @info("Per-readout factors ready", rank_per_readout=L_rank, readouts=nDyn, temporal_size=size(q), spatial_size=size(basis), per_readout_storage, per_readout_cache_size, spatial_bytes=sizeof(basis))
            basis isa RegeneratedSpatialBasis && @info("Regenerated factor storage", stats=regenerated_basis_stats(basis))
        end

        nfft_traj = lowrank_nodes(kspha, nfft_term_range, voxel_spacing)
        if host_master
            if local_channels
                q isa Matrix || (q = Array(q))
                basis isa Union{Matrix,PackedSpatialBasis} || (basis = Array(basis))
            end
            fold_rank_shared_phases!(q, kspha, nfft_traj, MatrixSize, nVox, nfft_center_correction)
            if local_channels
                return channel_shared_operator(q, basis, csm, mask_idx, nfft_traj, Tuple(MatrixSize), L_rank;
                    gpus, coil_batch_size=normal_coil_batch_size, options=normal_options, verbose)
            end
            return rank_shared_operator(q, basis, csm, mask_idx, nfft_traj, Tuple(MatrixSize), L_rank;
                gpus, sample_batch_size=normal_sample_batch_size, options=normal_options, verbose)
        end
        nfft_nodes = reshape(nfft_traj, length(nfft_term_range), nSam * nDyn) # ADC samples vary fastest within each readout.
        readout_cache = nothing
        if basis_layout === :per_readout && per_readout_storage in (:cpu, :regenerate)
            nfftplan = plan_nfft(arrayType, nfft_traj[:, :, 1], MatrixSize; m=3, σ=1.25)
            readout_plans = typeof(nfftplan)[]
            readout_cache = PerReadoutCache(basis, nfft_traj, MatrixSize;
                capacity=per_readout_cache_size, first_plan=nfftplan)
        elseif basis_layout === :per_readout
            readout_plans = [plan_nfft(arrayType, nfft_traj[:, :, dyn], MatrixSize; m=3, σ=1.25) for dyn in 1:nDyn]
            nfftplan = first(readout_plans)
        else
            nfftplan = plan_nfft(arrayType, nfft_nodes, MatrixSize; m=3, σ=1.25)
            readout_plans = typeof(nfftplan)[]
        end
        @assert eltype(nfftplan) == Complex{T} "NFFT plan precision must match the operator precision"
        if verbose @info("NFFT plans ready", basis_layout, trajectory_eltype=eltype(nfft_nodes), plan_eltype=eltype(nfftplan), nPoint=nSam * nDyn, nfft_per_forward=(basis_layout === :shared ? shared_rank : nDyn * L_rank) * nCha) end

        q_scale = inv(sqrt(T(nVox)))
        # `kspha` has already been processed by `prep_kspha`. Therefore a leading
        # zero in `recon_terms` makes this phase identically zero and disables the
        # zeroth-order correction without requiring a separate branch here.
        zeroth_phase = vec(Array{T,3}(kspha[1:1, :, :]))
        zeroth_correction = arrayType(exp.(Complex{T}(0, T(2π)) .* zeroth_phase))
        if nfft_center_correction
            # For an even dimension, AbstractNFFTs' integer-centred indices and
            # Grid's physical voxel centres differ by +1/2 voxel.  Odd dimensions
            # already share the same centre and must not receive this correction.
            # Fold the zeroth-order temporal phase, parity-aware centre phase, and
            # 1/sqrt(nVox) normalization into q once; ctprod! then uses their conjugates.
            center_phase = lowrank_center_phase(nfft_traj, MatrixSize)
            center_correction = arrayType(exp.(Complex{T}(0, T(2π)) .* center_phase))
            q .*= q_scale .* reshape(zeroth_correction .* center_correction, :, 1)
        else
            q .*= q_scale .* reshape(zeroth_correction, :, 1)
        end

        nGrid = prod(grid.matrixSize)
        workspace_samples = basis_layout === :per_readout ? nSam : nSam * nDyn
        function workspace_vector(n)
            vector = similar(q, Complex{T}, n)
            isnothing(owned_workspace) || push!(owned_workspace, vector)
            return vector
        end
        workspace = HighOrderLowRankWorkspace(
            fill!(workspace_vector(nGrid), 0),
            workspace_vector(nGrid),
            workspace_vector(workspace_samples),
            workspace_vector(workspace_samples),
            workspace_vector(nVox),
            workspace_vector(nVox),
            workspace_vector(nVox),
        )
        normal_backend = HighOrderNormalBackend(normal_distribution, copy(gpus), verbose, nothing, nothing)
        normal_backend.method = normal_method
        normal_backend.coil_batch_size = normal_coil_batch_size
        normal_backend.options = normal_options

        Mv = Mtu = arrayType(Vector{Complex{T}}(undef, 0))
        return HighOrderLowRankOp{T, Nothing, typeof(ctprod!), typeof(nfftplan), typeof(q), typeof(basis), typeof(csm), typeof(workspace), typeof(Mv)}(
            nSam, nVox, nCha, nDyn, L_rank,
            basis_layout, per_readout_storage, per_readout_cache_size, readout_cache, q, basis, csm,
            nfftplan, readout_plans, nfft_traj, mask_idx, grid.matrixSize, workspace, normal_backend,
            nRow, nCol, false, false, prod!, nothing, ctprod!,
            0, 0, 0,
            Mv, Mtu,
        )
    catch
        if weighted_cur
            # No operator took ownership. Release only the buffers allocated so far.
            for owned in (q, basis, csm, mask_idx, zeroth_correction, center_correction)
                release_projection_storage!(owned)
            end
            isnothing(owned_workspace) || foreach(CUDA.unsafe_free!, owned_workspace)
            if !isnothing(joint_basis_report)
                joint_basis_report[] = merge(joint_basis_report[], (;
                    construction_status=:not_computed, failure_reason=:executor_setup))
            end
        end
        rethrow()
    finally
        isnothing(caller_device) || CUDA.device!(caller_device)
    end
end


"""Gather coil maps as `(nVox, nCha)` in the same voxel order as the spatial basis."""
function masked_coil_maps(csm, mask_idx)
    coils = reshape(csm, :, size(csm, 4))
    maps = Matrix{eltype(csm)}(undef, length(mask_idx), size(coils, 2))
    Threads.@threads :dynamic for c in axes(coils, 2)
        for i in eachindex(mask_idx)
            maps[i, c] = coils[mask_idx[i], c]
        end
    end
    return maps
end


"""
    setup_pipelined_rank_operator(build, inputs, geometry, fixed, L_rank; kwargs...)

Prepare the rank workers while constructing fixed-rank Packed24 factors.
Charge the NUFFT nodes and any early pinned buffers to the host budget.
"""
function setup_pipelined_rank_operator(
    build,
    inputs,
    geometry,
    fixed,
    L_rank;
    input_budget,
    gpus,
    normal_options,
    normal_sample_batch_size,
    nfft_center_correction,
    joint_basis_report,
    verbose,
    )
    (; kspha, mask_idx_host) = inputs
    (; nfft_term_range, MatrixSize, voxel_spacing) = geometry
    nVox = length(mask_idx_host)
    nCha = haskey(inputs, :csm) ? size(inputs.csm, 4) : size(inputs.csm_host, 2)
    nodes = lowrank_nodes(kspha, nfft_term_range, voxel_spacing)
    nworker = rank_worker_count(fixed, nCha, length(gpus), normal_options)
    host_slack = input_budget.host_budget - input_budget.preparation_bytes - sizeof(nodes)
    try
        return with_rank_plans(nodes, mask_idx_host, MatrixSize, gpus, nworker, normal_options; host_slack) do preparation
            prepared = if haskey(inputs, :csm)
                csm_host = masked_coil_maps(inputs.csm, mask_idx_host)
                (; csm_host, mask_idx_host, times_host=inputs.times, kspha, grid=inputs.grid,
                    fieldmap=inputs.fieldmap, terms=geometry.residual_term_range)
            else
                inputs
            end
            extra = sizeof(nodes)
            batched = !isnothing(preparation) && is_rank_batched(normal_options)
            if batched
                extra += rank_batch_host_bytes(nworker, nVox, size(nodes, 2)*size(nodes, 3))
                prepared = merge(prepared, (; host_budget_snapshot=input_budget, resident_shards=true))
            end
            q, basis, _, _ = build(prepared, extra)
            CUDA.device!(first(gpus)) do
                # Leave room for the FFT plan being prepared on the primary GPU.
                buffer_bytes = if batched
                    reserve = rank_plan_bytes(MatrixSize, size(q, 1), nVox, normal_options)
                    Int(clamp(CUDA.free_memory() - reserve, 0, 256 << 20))
                else
                    0
                end
                fold_rank_shared_phases!(q, kspha, nodes, MatrixSize, nVox, nfft_center_correction; buffer_bytes)
                rank_shared_operator(q, basis, prepared.csm_host, mask_idx_host, nodes, MatrixSize, L_rank;
                    gpus, sample_batch_size=normal_sample_batch_size, options=normal_options, verbose, preparation)
            end
        end
    catch
        if !isnothing(joint_basis_report) && joint_basis_report[].construction_status === :computed
            joint_basis_report[] = merge(joint_basis_report[], (;
                construction_status=:not_computed, failure_reason=:executor_setup))
        end
        rethrow()
    end
end
