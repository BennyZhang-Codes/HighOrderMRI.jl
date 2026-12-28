@testset "multi-GPU normal operator" begin
    @test HighOrderMRI.balanced_channel_ranges(8, 3) == [1:3, 4:6, 7:8]
    @test_throws ArgumentError HighOrderMRI.balanced_channel_ranges(2, 3)

    # This integration test is opt-in because it creates persistent workers and
    # one NFFT plan on every selected GPU. It also lets machines with an unhealthy
    # or display-attached GPU exclude that device explicitly.
    if test_enabled("MULTIGPU_NORMAL")
        gpu_ids = test_gpus()
        length(gpu_ids) >= 2 || error("HIGHORDERMRI_TEST_GPUS must list at least two GPUs")
        CUDA.functional() || error("CUDA is not functional")

        nonuniform_path = Base.find_package("NonuniformFFTs")
        nonuniform_path === nothing && error(
            "The opt-in multi-GPU normal test requires NonuniformFFTs",
        )

        previous_backend = AbstractNFFTs.active_backend()
        source_op = nothing

        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            CUDA.device!(first(gpu_ids))

            grid, kspha, times, fieldmap, csm, mask, recon_terms =
                highorder_lowrank_test_data(nDyn=1, nX=8, nY=8)
            source_op = HighOrderLowRankOp(
                grid,
                kspha,
                times;
                fieldmap,
                csm,
                mask,
                recon_terms,
                arrayType=CuArray,
                gpus=gpu_ids,
                L_rank=2,
                rsvd_seed=0,
                rsvd_finalize=:gram,
                rsvd_backend=:kernel,
                rsvd_distribution=:single,
                normal_distribution=:channel,
            )

            nPoint = source_op.nSam * source_op.nDyn
            weights = Complex{T}.(CuArray(range(T(0.5), T(1.0); length=nPoint)))
            x = CUDA.randn(Complex{T}, prod(source_op.grid_size))
            source_arrays = map(field -> Array(getproperty(source_op, field)), (:q, :basis, :csm, :mask_idx))
            # Bad weights must not allocate workers or bind the normal cache.
            for invalid in (NaN, Inf, 2.0 * floatmax(T))
                @test_throws ArgumentError normalOperator(source_op, fill(invalid, nPoint))
                @test source_op.normal_backend.operator === nothing
                @test source_op.normal_backend.weights2 === nothing
            end
            forward_reference = source_op * x
            adjoint_reference = adjoint(source_op) * forward_reference

            kspace = source_op * x
            kspace .*= repeat(abs2.(weights), source_op.nCha)
            reference = adjoint(source_op) * kspace

            W = WeightingOp(Complex{T}; weights, rep=source_op.nCha)
            E = ∘(W, source_op)
            normal_op = normalOperator(E)
            result = normal_op * x
            relative_error = norm(result - reference) / max(norm(reference), eps(T))
            @test normal_op isa HighOrderMRI.HighOrderLowRankNormalOp
            @test size(normal_op) == (prod(source_op.grid_size), prod(source_op.grid_size))
            @test ishermitian(normal_op)
            @test relative_error < T(1e-4)

            cached_backend = source_op.normal_backend.operator
            primary_shard = first(cached_backend.state.shards)
            # Primary-GPU storage is shared, but each owner must have its own
            # handle so closing the normal backend leaves the parent usable.
            for field in (:q, :basis, :csm, :mask_idx)
                borrowed = getproperty(primary_shard, field)
                owned = getproperty(source_op, field)
                @test borrowed !== owned
                @test pointer(borrowed) == pointer(owned)
            end
            @test cached_backend.state.mask_idx !== source_op.mask_idx
            @test pointer(cached_backend.state.mask_idx) == pointer(source_op.mask_idx)
            second_view = normalOperator(E)
            @test second_view isa HighOrderMRI.HighOrderLowRankNormalOp
            @test source_op.normal_backend.operator === cached_backend
            close(second_view)
            @test !cached_backend.state.released

            state = cached_backend.state
            tasks = [worker.task for worker in state.workers]
            close(source_op)
            @test cached_backend.state.released
            @test !isempty(tasks) && all(istaskdone, tasks)
            @test isempty(state.workers) && isempty(state.shards)
            @test isempty(state.host_input) && isempty(state.host_outputs)
            for buffer in (state.mask_idx, state.primary_input, state.primary_sum)
                @test_throws ArgumentError CUDA.device(buffer)
            end
            @test source_op.normal_backend.operator === nothing

            # Closing the parent is idempotent, including when other normal
            # views still reference the already released state.
            close(source_op)
            @test source_op.normal_backend.operator === nothing

            for (field, original) in zip((:q, :basis, :csm, :mask_idx), source_arrays)
                @test Array(getproperty(source_op, field)) == original
            end
            @test norm(source_op * x - forward_reference) / max(norm(forward_reference), eps(T)) < T(1e-4)
            @test norm(adjoint(source_op) * forward_reference - adjoint_reference) / max(norm(adjoint_reference), eps(T)) < T(1e-4)

            rebuilt_normal = normalOperator(E)
            @test source_op.normal_backend.operator !== cached_backend
            @test norm(rebuilt_normal * x - result) / max(norm(result), eps(T)) < T(1e-4)
            rebuilt_backend = source_op.normal_backend.operator
            close(source_op)
            @test rebuilt_backend.state.released
            close(source_op)
            @test source_op.normal_backend.operator === nothing
        finally
            if source_op !== nothing
                close(source_op)
                @test source_op.normal_backend.operator === nothing
            end
            AbstractNFFTs.set_active_backend!(previous_backend)
            CUDA.device!(first(gpu_ids))
        end
    end
end


@testset "shared adjoint reuses channel workers" begin
    if test_enabled("MULTIGPU_NORMAL")
        gpu_ids = test_gpus()
        previous_backend = AbstractNFFTs.active_backend()
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            for FT in (Float32, Float64)
                @testset "$FT" begin
                    CUDA.device!(first(gpu_ids))
                    _, k, times, fieldmap, _, mask, terms =
                        highorder_lowrank_test_data(nDyn=3, nX=8, nY=6)
                    grid = Grid(8, 6, 1, one(FT), one(FT), one(FT))
                    # Seven distinct complex coil maps exercise uneven channel
                    # shards, conjugation, and a fully zero coil.
                    csm = Complex{FT}[
                        c == 7 ? 0 : (FT(0.5) + FT(v + c) / 100) * cis(FT(v * c) / 17)
                        for v in 1:48, c in 1:7
                    ]
                    op = HighOrderLowRankOp(grid, FT.(k), FT.(times);
                        fieldmap=FT.(fieldmap), csm=reshape(csm, 8, 6, 7), mask,
                        recon_terms=terms, arrayType=CuArray, gpus=gpu_ids,
                        L_rank=2, rsvd_seed=13, rsvd_finalize=:gram,
                        rsvd_backend=:kernel, rsvd_distribution=:single,
                        normal_distribution=:channel)
                    try
                        nPoint = op.nSam * op.nDyn
                        data = CUDA.randn(Complex{FT}, size(op, 1))
                        x = CUDA.randn(Complex{FT}, size(op, 2))
                        serial = adjoint(op) * data
                        forward = op * x
                        weights = CuArray(Complex{FT}.(range(FT(0.4), FT(1.2); length=nPoint)))
                        weighted_serial = adjoint(op) * (data .* repeat(weights, op.nCha))
                        W = WeightingOp(Complex{FT}; weights, rep=op.nCha)
                        E = W ∘ op
                        normal = normalOperator(E)
                        before = normal * x
                        parallel = adjoint(op) * data
                        weighted_parallel = adjoint(E) * data
                        tolerance = FT === Float32 ? FT(2e-5) : FT(1e-11)
                        @test norm(parallel - serial) / norm(serial) < tolerance
                        @test norm(weighted_parallel - weighted_serial) / norm(weighted_serial) < tolerance
                        @test abs(dot(forward, data) - dot(x, parallel)) /
                            max(abs(dot(forward, data)), abs(dot(x, parallel))) < tolerance
                        @test norm(normal * x - before) / norm(before) < tolerance
                        @test Array(parallel)[findall(!, vec(mask))] ==
                            zeros(Complex{FT}, count(!, mask))

                        # Mask-sized outputs retain the standalone fallback.
                        masked = CUDA.zeros(Complex{FT}, op.nVox)
                        HighOrderMRI.ctprod!(masked, op, data)
                        @test norm(Array(masked) - Array(serial)[vec(mask)]) /
                            norm(Array(serial)[vec(mask)]) < tolerance
                        close(op)
                        @test norm(adjoint(op) * data - serial) / norm(serial) < tolerance
                    finally
                        close(op)
                    end
                end
            end
        finally
            AbstractNFFTs.set_active_backend!(previous_backend)
            CUDA.device!(first(gpu_ids))
        end
    end
end

@testset "distributed shared update with zero energy" begin
    if test_enabled("MULTIGPU_NORMAL")
        gpu_ids = test_gpus()
        for FT in (Float32, Float64)
            workspace = HighOrderMRI.DistributedRSVDWorkspace(
                zeros(FT, 67), zeros(FT, 67, 1), 3, 3, 3, gpu_ids)
            shared = nothing
            try
                shared = HighOrderMRI.DistributedSharedSpatialBasis(workspace, 3, 3, FT(1e-3))
                V = Complex{FT}[cis(FT(2π * (v - 1) * (r - 1) / 67)) / sqrt(FT(67))
                    for v in 1:67, r in 1:3]
                for dyn in 1:3
                    input = dyn == 2 ? V : zeros(Complex{FT}, size(V))
                    done = Vector{Nothing}(undef, length(workspace.workers))
                    HighOrderMRI.run_on_workers!(done, workspace.workers) do i
                        shard = workspace.shards[i]
                        CUDA.@sync copyto!(shard.v_scaled, input[shard.voxels, :])
                        nothing
                    end
                    error, added = HighOrderMRI.update_distributed_shared_basis!(
                        shared, workspace, dyn, FT(sum(abs2, input)))
                    @test added == (dyn == 2 ? 3 : 0)
                    @test shared.rank == (dyn == 1 ? 0 : 3)
                    @test error <= shared.tol
                    if dyn != 2
                        residuals = Vector{Matrix{Complex{FT}}}(undef, length(workspace.workers))
                        HighOrderMRI.run_on_workers!(residuals, workspace.workers) do i
                            Array(shared.shards[i].residual)
                        end
                        @test all(iszero, Iterators.flatten(residuals))
                    end
                end
            finally
                try
                    HighOrderMRI.release_distributed_workspaces!(workspace, shared)
                finally
                    HighOrderMRI.shutdown_distributed_workers!(workspace.workers)
                end
            end
        end
    end
end
