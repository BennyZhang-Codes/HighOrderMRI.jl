mutable struct DistributedSharedBasisShard{T<:AbstractFloat}
    gpu_id      :: Int
    voxels      :: UnitRange{Int}

    basis       :: CuMatrix{Complex{T}}
    residual    :: CuMatrix{Complex{T}}
    residual64  :: CuMatrix{ComplexF64}

    small       :: CuMatrix{Complex{T}}
    gram        :: CuMatrix{ComplexF64}
    transform   :: CuMatrix{Complex{T}}

    released    :: Bool
end


mutable struct DistributedSharedSpatialBasis{T<:AbstractFloat}
    shards      :: Vector{DistributedSharedBasisShard{T}}

    coeff       :: Array{Complex{T},3}

    rank        :: Int
    max_rank    :: Int
    L_rank      :: Int
    nVox        :: Int
    tol         :: T
    errors      :: Vector{T}
end

function DistributedSharedSpatialBasis(
    rsvd_workspace :: DistributedRSVDWorkspace{T},
    nDyn           :: Int,
    max_rank       :: Int,
    tol            :: T,
) where {T<:AbstractFloat}

    @assert nDyn > 0
    @assert max_rank > 0
    @assert max_rank <= rsvd_workspace.nVox
    @assert tol >= zero(T)

    L_rank = rsvd_workspace.L_rank

    nShard = length(rsvd_workspace.shards)

    shards = Vector{DistributedSharedBasisShard{T}}(undef, nShard)

    run_on_workers!(shards, rsvd_workspace.workers) do i
        rsvd_shard = rsvd_workspace.shards[i]
        nLocal = length(rsvd_shard.voxels)
        basis = CUDA.zeros(Complex{T}, nLocal, max_rank)
        residual = CUDA.zeros(Complex{T}, nLocal, L_rank)
        residual64 = T === Float64 ? residual : CUDA.zeros(ComplexF64, nLocal, L_rank)

        DistributedSharedBasisShard{T}(
            rsvd_shard.gpu_id,
            rsvd_shard.voxels,
            basis,
            residual,
            residual64,
            CUDA.zeros(Complex{T}, max_rank, L_rank),
            CUDA.zeros(ComplexF64, L_rank, L_rank),
            CUDA.zeros(Complex{T}, L_rank, L_rank),
            false,
        )
    end

    coeff = zeros(Complex{T}, max_rank, L_rank, nDyn)

    return DistributedSharedSpatialBasis(shards, coeff, 0, max_rank, L_rank, rsvd_workspace.nVox, tol, zeros(T, nDyn))
end


function release_distributed_shared_shard!(shard::DistributedSharedBasisShard)
    shard.released && return nothing

    # See release_distributed_rsvd_shard!: do not retry a partially completed
    # cleanup on a CUDA context that may already be in an error state.
    shard.released = true

    CUDA.unsafe_free!(shard.basis)
    CUDA.unsafe_free!(shard.residual)
    shard.residual64 === shard.residual || CUDA.unsafe_free!(shard.residual64)
    CUDA.unsafe_free!(shard.small)
    CUDA.unsafe_free!(shard.gram)
    CUDA.unsafe_free!(shard.transform)

    return nothing
end


function release_distributed_workspaces!(
    rsvd_workspace::DistributedRSVDWorkspace{T},
    shared::Union{Nothing, DistributedSharedSpatialBasis{T}}=nothing,
) where {T<:AbstractFloat}

    if shared !== nothing
        @assert length(shared.shards) == length(rsvd_workspace.shards)
    end

    completed = Vector{Nothing}(undef, length(rsvd_workspace.workers))
    run_on_workers!(
        completed,
        rsvd_workspace.workers;
        phase=:workspace_release,
    ) do i
        # All setup kernels must finish before any backing allocation is
        # returned to CUDA.jl's memory pool.
        CUDA.synchronize()

        if shared !== nothing
            release_distributed_shared_shard!(shared.shards[i])
        end
        release_distributed_rsvd_shard!(rsvd_workspace.shards[i])

        # unsafe_free! returns arrays to the pool; reclaim trims that device's
        # pool while the owning worker still has the correct CUDA context.
        CUDA.reclaim()
        nothing
    end

    return nothing
end

function update_distributed_shared_basis!(
    shared        :: DistributedSharedSpatialBasis{T},
    rsvd_workspace:: DistributedRSVDWorkspace{T},
    dyn           :: Int,
    total_energy  :: T;
    no_add_check  :: Bool = false,
) where {T<:AbstractFloat}

    @assert 1 <= dyn <= size(shared.coeff, 3)
    @assert length(shared.shards) == length(rsvd_workspace.shards)

    r = shared.rank
    L = shared.L_rank
    nShard = length(shared.shards)

    fill!(@view(shared.coeff[:, :, dyn]), zero(Complex{T}))

    correction = zeros(Complex{T}, r, L)
    # ----------------------------------------------------------
    # 第一次投影：
    # C = Σ_g B_gᴴ V_g
    # R_g = V_g - B_g C
    # ----------------------------------------------------------
    if r > 0
        local_projection = Vector{Matrix{Complex{T}}}(undef, nShard)

        run_on_workers!(local_projection, rsvd_workspace.workers) do i
            shared_shard = shared.shards[i]
            rsvd_shard = rsvd_workspace.shards[i]

            B = @view shared_shard.basis[:, 1:r]
            projection = @view shared_shard.small[1:r, :]

            @assert shared_shard.gpu_id == rsvd_shard.gpu_id
            @assert shared_shard.voxels == rsvd_shard.voxels

            # Copy and project on the same worker stream. Only the completed
            # projection is needed by the CPU before the next stage.
            CUDA.@sync begin
                copyto!(shared_shard.residual, rsvd_shard.v_scaled)
                CUDA.CUBLAS.gemm!(
                    'C', 'N',
                    one(Complex{T}),
                    B,
                    rsvd_shard.v_scaled,
                    zero(Complex{T}),
                    projection,
                )
            end

            Array(projection)
        end

        C = zeros(Complex{T}, r, L)

        for projection in local_projection
            C .+= projection
        end

        @views shared.coeff[1:r, :, dyn] .= C

        # ------------------------------------------------------
        # R_g -= B_g C
        # correction_g = B_gᴴ R_g
        # ------------------------------------------------------
        local_correction = Vector{Matrix{Complex{T}}}(undef, nShard)

        run_on_workers!(local_correction, rsvd_workspace.workers) do i
            shared_shard = shared.shards[i]

            B = @view shared_shard.basis[:, 1:r]
            small = @view shared_shard.small[1:r, :]

            copyto!(small, C)

            CUDA.@sync begin
                mul!(shared_shard.residual, B, small, -one(Complex{T}), one(Complex{T}))
                # mul!(small, adjoint(B), shared_shard.residual)
                CUDA.CUBLAS.gemm!(
                    'C', 'N',
                    one(Complex{T}),
                    B,
                    shared_shard.residual,
                    zero(Complex{T}),
                    small,
                )
            end

            Array(small)
        end

        for local_value in local_correction
            correction .+= local_value
        end

        @views shared.coeff[1:r, :, dyn] .+= correction

    end

    if total_energy <= eps(T)
        # Preserve the residual workspace even when no Gram matrix is needed.
        outputs = Vector{Nothing}(undef, nShard)
        run_on_workers!(outputs, rsvd_workspace.workers) do i
            shard = shared.shards[i]
            CUDA.@sync begin
                if r == 0
                    copyto!(shard.residual, rsvd_workspace.shards[i].v_scaled)
                else
                    small = @view shard.small[1:r, :]
                    copyto!(small, correction)
                    mul!(shard.residual, view(shard.basis, :, 1:r), small,
                        -one(Complex{T}), one(Complex{T}))
                end
            end
            nothing
        end
        shared.errors[dyn] = zero(T)
        return zero(T), 0
    end

    # A no-add decision needs only tr(R'R), not its full spectrum. Keep
    # the original two-pass projection and exact residual, then reduce its
    # norm in FP64. This avoids a cancellation-prone subtraction of energies.
    residual_ready = false
    if no_add_check && r > 0
        partial_energy = Vector{Float64}(undef, nShard)
        run_on_workers!(partial_energy, rsvd_workspace.workers) do i
            shard = shared.shards[i]
            small = @view shard.small[1:r, :]
            copyto!(small, correction)
            CUDA.@sync begin
                mul!(shard.residual, view(shard.basis, :, 1:r), small,
                    -one(Complex{T}), one(Complex{T}))
                if T !== Float64
                    shard.residual64 .= shard.residual
                end
            end
            Float64(sum(abs2, shard.residual64))
        end
        residual_ready = true
        residual_energy = sum(partial_energy)
        allowed_energy = Float64(shared.tol)^2 * Float64(total_energy)
        # Both the nonnegative FP64 sum and the original Gram/eigen trace
        # have roundoff. Reject a conservative interval near the threshold.
        guard = 64 * eps(Float64) * shared.nVox * L
        if isfinite(residual_energy) && residual_energy >= 0 &&
           guard < 0.01 && residual_energy <= allowed_energy * (1 - guard)
            relative_error = T(sqrt(residual_energy / Float64(total_energy)))
            shared.errors[dyn] = relative_error
            return relative_error, 0
        end
    end

    # ----------------------------------------------------------
    # G = Σ_g R_gᴴR_g
    # ----------------------------------------------------------
    local_grams = Vector{Matrix{ComplexF64}}(undef, nShard)
    run_on_workers!(local_grams, rsvd_workspace.workers) do i
        shared_shard = shared.shards[i]

        @assert shared_shard.gpu_id == rsvd_workspace.shards[i].gpu_id
        @assert shared_shard.voxels == rsvd_workspace.shards[i].voxels

        # Finish the second orthogonalization and compute its Gram on the same
        # stream. The CPU only needs the completed Gram, not the residual.
        # Float32 Gram noise can hide energy below the shared tolerance.
        CUDA.@sync begin
            if !residual_ready
                if r == 0
                    copyto!(shared_shard.residual, rsvd_workspace.shards[i].v_scaled)
                else
                    small = @view shared_shard.small[1:r, :]
                    copyto!(small, correction)
                    mul!(shared_shard.residual, view(shared_shard.basis, :, 1:r), small,
                        -one(Complex{T}), one(Complex{T}))
                end
                if T !== Float64
                    shared_shard.residual64 .= shared_shard.residual
                end
            end
            mul!(shared_shard.gram, adjoint(shared_shard.residual64), shared_shard.residual64)
        end

        Array(shared_shard.gram)
    end

    gram = zeros(ComplexF64, L, L)

    for local_gram in local_grams
        gram .+= local_gram
    end

    gram .= (gram .+ adjoint(gram)) .* 0.5

    eig = eigen(Hermitian(gram))

    order = sortperm(real.(eig.values); rev=true)

    values = max.(real.(eig.values[order]), 0.0)

    vectors = eig.vectors[:, order]

    if !isempty(values)
        numerical_threshold = eps(Float64) * max(maximum(values), 1.0)
        values[values .< numerical_threshold] .= 0.0
    end

    allowed_energy = Float64(shared.tol)^2 * Float64(total_energy)

    remaining_energy = sum(values)
    n_add = 0

    while n_add < L && remaining_energy > allowed_energy
        n_add += 1
        remaining_energy = n_add == L ? 0.0 : sum(@view values[(n_add + 1):L])
    end

    relative_error = T(sqrt(max(remaining_energy, 0.0) / total_energy))

    if n_add == 0
        shared.errors[dyn] = relative_error
        return relative_error, 0
    end

    if r + n_add > shared.max_rank
        error(
            "Distributed shared basis rank limit exceeded: " *
            "dynamic=$dyn, current_rank=$r, " *
            "required_rank=$(r + n_add), " *
            "max_rank=$(shared.max_rank), " *
            "estimated_relative_error=$relative_error"
        )
    end

    selected_values = values[1:n_add]

    if any(selected_values .<= 0.0)
        error("Cannot normalize distributed shared basis " * "at dynamic=$dyn: non-positive residual eigenvalue")
    end

    # transform = W / sqrt(λ)
    transform_cpu = Complex{T}.(vectors[:, 1:n_add] .* reshape(inv.(sqrt.(selected_values)), 1, :))
    new_rows = (r + 1):(r + n_add)

    # ----------------------------------------------------------
    # Bnew_g = R_g * transform
    # Cnew = Σ_g Bnew_gᴴ Vscaled_g
    # ----------------------------------------------------------
    local_new_coeff = Vector{Matrix{Complex{T}}}(undef, nShard)
    run_on_workers!(local_new_coeff, rsvd_workspace.workers) do i
        shared_shard = shared.shards[i]
        rsvd_shard = rsvd_workspace.shards[i]

        transform = @view shared_shard.transform[:, 1:n_add]
        copyto!(transform, transform_cpu)

        B_new = @view shared_shard.basis[:, new_rows]
        small_new = @view shared_shard.small[1:n_add, :]

        CUDA.@sync begin
            mul!(B_new, shared_shard.residual, transform)
            # mul!(small_new, adjoint(B_new), rsvd_shard.v_scaled)
            CUDA.CUBLAS.gemm!(
                'C', 'N',
                one(Complex{T}),
                B_new,
                rsvd_shard.v_scaled,
                zero(Complex{T}),
                small_new,
            )
        end
        Array(small_new)
    end

    C_new = zeros(Complex{T}, n_add, L)

    for local_value in local_new_coeff
        C_new .+= local_value
    end

    @views shared.coeff[new_rows, :, dyn] .= C_new

    shared.rank += n_add
    shared.errors[dyn] = relative_error

    return relative_error, n_add
end


function gather_distributed_shared_basis(
    shared::DistributedSharedSpatialBasis{T},
    workspace::DistributedRSVDWorkspace{T},
) where {T<:AbstractFloat}

    r = shared.rank

    if r == 0
        return zeros(Complex{T}, shared.nVox, 0)
    end

    local_parts = Vector{Matrix{Complex{T}}}(undef, length(shared.shards))

    run_on_workers!(local_parts, workspace.workers) do i
        shard = shared.shards[i]
        Array(@view shard.basis[:, 1:r])
    end

    basis = zeros(Complex{T}, shared.nVox, r)

    for (i, shard) in enumerate(shared.shards)
        basis[shard.voxels, :] .= local_parts[i]
    end

    return basis
end

"""
    distributed_incremental_basis(times_host, fieldmap_host, bf_err_host,
                                  kspha_err_host; gpus, L_rank, kwargs...)

Build the shared spatial basis across `gpus` using the same host inputs as
`incremental_shared_basis`. Partition voxels across GPUs and reuse each
worker's rSVD and shared basis workspaces for all readouts. The host sums
the local projections and residual Gram matrices `R_g' * R_g`. With
`shared_noadd_check=true`, a sufficiently small residual norm lets the
workers skip the Gram calculation for that update.

Return `(q, basis, rank, errors)` on the host. The factors `q` and `basis`
have sizes `(nSam*nDyn, rank)` and `(nVox, rank)` and satisfy `E ≈ q * basis'`.
Each entry of `errors` measures the relative compression error for one readout.
Workers synchronize and release their shared basis and rSVD workspaces before
shutting down.
"""
function distributed_incremental_basis(
    times_host :: Matrix{T},
    fieldmap_host,
    bf_err_host,
    kspha_err_host;
    gpus,
    L_rank,
    rsvd_seed,
    rsvd_chunk,
    rsvd_oversample,
    rsvd_backend,
    effective_shared_rank_max,
    shared_basis_tol,
    shared_noadd_check,
    verbose,
    ) where T
    nSam, nDyn = size(times_host)
    L_total = L_rank + rsvd_oversample
    distributed_workspace = DistributedRSVDWorkspace(
        fieldmap_host,
        bf_err_host,
        nSam,
        L_total,
        L_rank,
        gpus;
        rsvd_backend,
        rsvd_chunk,
        kernel_tiling=true,
    )
    distributed_shared = nothing
    try
        distributed_shared = DistributedSharedSpatialBasis(distributed_workspace, nDyn, effective_shared_rank_max, shared_basis_tol)

        # [nSam, L_rank, nDyn]
        u_host = zeros(Complex{T}, nSam, L_rank, nDyn)

        rsvd_time = 0.0
        shared_time = 0.0
        rsvd_timing = DistributedRSVDTiming()
        for dyn = 1:nDyn
            times_dyn = times_host[:, dyn]
            kspha_err_dyn = kspha_err_host[:, :, dyn]

            t0 = time_ns()
            u_trunc, total_energy = perform_rsvd_multi_gpu!(
                distributed_workspace,
                times_dyn,
                kspha_err_dyn;
                seed=rsvd_seed + dyn - 1,
                timing=rsvd_timing,
            )
            rsvd_time += (time_ns() - t0) * 1e-9

            @views u_host[:, :, dyn] .= u_trunc

            t0 = time_ns()
            relative_error, n_added = update_distributed_shared_basis!(distributed_shared, distributed_workspace, dyn, total_energy;
                no_add_check=shared_noadd_check)
            shared_time += (time_ns() - t0) * 1e-9

            if verbose @info("Distributed shared spatial basis update", dyn=dyn, added=n_added, rank=distributed_shared.rank, relative_error=relative_error) end
        end
        profiled_rsvd_time = distributed_rsvd_total_time(rsvd_timing)
        timing_denominator = max(profiled_rsvd_time, eps(Float64))
        if verbose @info(
            "Distributed rSVD phase timing",
            n_dynamic=rsvd_timing.n_calls,
            forward_time=rsvd_timing.forward_time,
            qr_time=rsvd_timing.qr_time,
            adjoint_gram_time=rsvd_timing.adjoint_gram_time,
            finalize_time=rsvd_timing.finalize_time,
            profiled_total=profiled_rsvd_time,
            outer_total=rsvd_time,
            unaccounted_time=max(rsvd_time - profiled_rsvd_time, 0.0),
            mean_per_dynamic_ms=1e3 * profiled_rsvd_time / max(rsvd_timing.n_calls, 1),
            forward_fraction=rsvd_timing.forward_time / timing_denominator,
            qr_fraction=rsvd_timing.qr_time / timing_denominator,
            adjoint_gram_fraction=rsvd_timing.adjoint_gram_time / timing_denominator,
            finalize_fraction=rsvd_timing.finalize_time / timing_denominator,
        ) end
        if verbose @info "Distributed setup timing" rsvd_time shared_time total=rsvd_time+shared_time end

        shared_rank_local = distributed_shared.rank
        errors_local = copy(distributed_shared.errors)

        basis_host_local = gather_distributed_shared_basis(distributed_shared, distributed_workspace)

        q_host_local = shared_temporal_basis(u_host, distributed_shared.coeff, shared_rank_local)
        return q_host_local, basis_host_local, shared_rank_local, errors_local
    finally
        try
            release_distributed_workspaces!(distributed_workspace, distributed_shared)
        finally
            shutdown_distributed_workers!(distributed_workspace.workers)
        end
    end
end
