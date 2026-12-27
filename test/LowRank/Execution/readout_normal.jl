@testset "per-readout prefetch queue" begin
    if test_enabled("MULTIGPU_NORMAL")
        gpu_ids = test_gpus()
        length(gpu_ids) >= 2 || error("At least two healthy GPUs are required")
        previous_backend = AbstractNFFTs.active_backend()
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            CUDA.device!(first(gpu_ids))
            for nZ in (1, 10), nDyn in (1, 7)
                data = per_readout_test_problem(; nDyn, nZ)
                common = (; fieldmap=data.fieldmap, csm=data.csm, mask=data.mask,
                    arrayType=CuArray, gpus=gpu_ids, L_rank=2, rsvd_oversample=2,
                    rsvd_seed=2026, rsvd_finalize=:gram, rsvd_backend=:kernel,
                    rsvd_distribution=:voxel, normal_distribution=:channel,
                    method=:per_readout)
                resident = HighOrderLowRankOp(data.grid, data.kspha, data.times; common...)
                x = CuArray(data.x)
                y = CUDA.randn(ComplexF32, size(resident, 1))
                fwd = resident*x
                adj = adjoint(resident)*y
                weights = CuArray(
                    complex.(collect(range(T(0.5), one(T); length=size(data.times, 1)*size(data.times, 2)))),
                )
                reference = adjoint(resident)*(fwd .* repeat(abs2.(weights), resident.nCha))
                @testset "bounded per-readout staging" begin
                    for capacity in (1, 2, 5)
                        op = HighOrderLowRankOp(data.grid, data.kspha, data.times; common...,
                            per_readout_storage=:cpu, per_readout_cache_size=capacity)
                        @test op.basis isa Matrix{ComplexF32}
                        @test length(op.readout_cache.basis)==min(capacity, nDyn)
                        @test length(op.readout_cache.staging)==1
                        @test length(op.readout_cache.plans)==1
                        @test isempty(op.readout_plans)
                        for _ = 1:2
                            @test norm(Array(op*x-fwd))/norm(Array(fwd)) < 1.0f-4
                            @test norm(Array(adjoint(op)*y-adj))/norm(Array(adj)) < 1.0f-4
                        end
                        W = WeightingOp(ComplexF32; weights, rep=op.nCha)
                        N = normalOperator(W ∘ op)
                        @test norm(Array(N*x-reference))/norm(Array(reference)) < 1.0f-4
                        backend = op.normal_backend.operator
                        # Once the normal backend exists, adjoints reuse its
                        # GPU workers. Compare with the resident reference
                        # and verify both weighting and adjointness.
                        transfers_before =
                            sum(shard.readout_cache.transfers for shard in backend.state.shards)
                        parallel_adj = adjoint(op) * y
                        transfers_after = sum(shard.readout_cache.transfers for shard in backend.state.shards)
                        @test 0 <= transfers_after-transfers_before <= nDyn
                        @test norm(Array(parallel_adj-adj))/norm(Array(adj)) < 1.0f-4
                        @test abs(dot(fwd, y)-dot(x, parallel_adj)) /
                              max(abs(dot(fwd, y)), abs(dot(x, parallel_adj))) < 1.0f-4
                        weighted_reference = adjoint(resident) * (y .* repeat(conj.(weights), resident.nCha))
                        weighted_actual = adjoint(W ∘ op) * y
                        @test norm(Array(weighted_actual-weighted_reference)) /
                              norm(Array(weighted_reference)) < 1.0f-4
                        @test norm(Array(N*x-reference))/norm(Array(reference)) < 1.0f-4
                        @test norm(Array(op*x-fwd))/norm(Array(fwd)) < 1.0f-4
                        caches = [shard.readout_cache for shard in backend.state.shards]
                        @test !isempty(caches) && all(cache.source === op.basis for cache in caches)
                        @test all(length(cache.basis)==min(capacity, nDyn) for cache in caches)
                        stats = HighOrderMRI.per_readout_cache_stats(op.readout_cache)
                        @test nDyn <= stats.transfers <= 5*nDyn
                        @test stats.transferred_bytes ==
                              stats.transfers*size(op.basis, 1)*op.L*sizeof(ComplexF32)
                        close(op)
                        @test all(cache.released for cache in caches)
                        @test norm(Array(op*x-fwd))/norm(Array(fwd)) < 1.0f-4
                        N2 = normalOperator(W ∘ op)
                        @test norm(Array(N2*x-reference))/norm(Array(reference)) < 1.0f-4
                        close(op)
                    end
                end
                close(resident)
            end
            @testset "single-device factor finalization" begin
                data = per_readout_test_problem(; nDyn=3)
                x = CuArray(data.x)
                for finalize in (:gram, :svd)
                    common = (; fieldmap=data.fieldmap, csm=data.csm, mask=data.mask,
                        arrayType=CuArray, gpus=[first(gpu_ids)], L_rank=2,
                        rsvd_oversample=2, rsvd_seed=2026, rsvd_finalize=finalize,
                        rsvd_backend=:kernel, rsvd_distribution=:single,
                        method=:per_readout)
                    resident = HighOrderLowRankOp(data.grid, data.kspha, data.times; common...)
                    staged = HighOrderLowRankOp(data.grid, data.kspha, data.times; common...,
                        per_readout_storage=:cpu, per_readout_cache_size=2)
                    reference = resident*x
                    @test norm(Array(staged*x-reference))/norm(Array(reference)) < 1.0f-4
                    @test staged.basis isa Matrix{ComplexF32}
                    close(resident)
                    close(staged)
                end
            end
        finally
            AbstractNFFTs.set_active_backend!(previous_backend)
            CUDA.device!(first(gpu_ids))
        end
    end
end

@testset "readout-distributed normal operator" begin
    data = per_readout_test_problem()
    @test_throws ArgumentError HighOrderLowRankOp(data.grid, data.kspha, data.times;
        fieldmap=data.fieldmap, csm=data.csm, mask=data.mask,
        normal_distribution=:readout)

    if test_enabled("MULTIGPU_NORMAL")
        gpu_ids = test_gpus()
        previous_backend = AbstractNFFTs.active_backend()
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            CUDA.device!(first(gpu_ids))
            @testset "nZ=$nZ, nDyn=$nDyn, nCha=$nCha" for nZ in (1, 10), nDyn in (1, 7), nCha in (1, 2)
                data = per_readout_test_problem(; nZ, nDyn)
                # One coil also verifies that readout distribution can use more
                # GPUs than there are coils, unlike channel distribution.
                coil_maps = selectdim(data.csm, ndims(data.csm), 1:nCha)
                common = (; fieldmap=data.fieldmap, csm=coil_maps, mask=data.mask,
                    arrayType=CuArray, gpus=gpu_ids, L_rank=2, rsvd_oversample=2,
                    rsvd_seed=2026, rsvd_finalize=:gram, rsvd_backend=:kernel,
                    rsvd_distribution=:single, method=:per_readout)
                reference_op = HighOrderLowRankOp(data.grid, data.kspha, data.times; common...)
                x = CuArray(data.x)
                z = CUDA.randn(ComplexF32, length(x))
                y = CUDA.randn(ComplexF32, size(reference_op, 1))
                nPoint = size(data.times, 1) * nDyn
                weights = CuArray(
                    ComplexF32.(range(0.5, 1; length=nPoint)) .*
                    cis.(Float32.(range(-0.2, 0.3; length=nPoint))),
                )
                forward_reference = reference_op * x
                adjoint_reference = adjoint(reference_op) * y
                normal_reference = adjoint(reference_op) * (forward_reference .* repeat(abs2.(weights), nCha))
                for (storage, capacity) in ((:cpu, 1), (:cpu, 5), (:gpu, 5))
                    op = HighOrderLowRankOp(data.grid, data.kspha, data.times; common...,
                        normal_distribution=:readout, per_readout_storage=storage,
                        per_readout_cache_size=capacity)
                    W = WeightingOp(ComplexF32; weights, rep=nCha)
                    E = W ∘ op
                    N = normalOperator(E)
                    state = op.normal_backend.operator.state
                    @test state.distribution === :readout
                    @test length(state.workers) == min(nDyn, length(gpu_ids))
                    @test reduce(vcat, collect(s.readouts) for s in state.shards) == collect(1:nDyn)
                    @test all(s.channels == 1:nCha for s in state.shards)
                    @test pointer(first(state.shards).csm) == pointer(op.csm)
                    if storage === :gpu
                        @test all(isnothing(s.readout_cache) for s in state.shards)
                    end
                    for _ = 1:2
                        if storage === :cpu
                            before = sum(s.readout_cache.transfers for s in state.shards)
                        end
                        result = N * x
                        if storage === :cpu
                            after = sum(s.readout_cache.transfers for s in state.shards)
                            @test 0 <= after - before <= nDyn
                        end
                        @test per_readout_relative_error(Array(result), Array(normal_reference)) < 1.0f-4
                    end
                    Nx, Nz = N * x, N * z
                    @test abs(dot(z, Nx) - dot(Nz, x)) /
                          max(abs(dot(z, Nx)), abs(dot(Nz, x)), eps(Float32)) < 1.0f-4
                    @test real(dot(x, Nx)) > 0
                    if storage === :cpu && capacity > 1 && nDyn > length(state.workers) && nZ == 1 &&
                       nCha == 2
                        # Fail the second prefetch on one worker. The first copy must
                        # drain, and the retry below must still have its coil maps.
                        shard = last(state.shards)
                        cache = shard.readout_cache
                        source = cache.source
                        transfers = cache.transfers
                        fill!(cache.resident, 0)
                        try
                            cache.source = source[:, 1:(first(shard.readouts)*cache.rank)]
                            @test_throws HighOrderMRI.DistributedGPUWorkerError adjoint(op) * y
                            @test cache.transfers == transfers + 1
                            @test !any(cache.uncounted)
                        finally
                            cache.source = source
                        end
                    end
                    @test per_readout_relative_error(Array(adjoint(op) * y), Array(adjoint_reference)) <
                          1.0f-4
                    @test per_readout_relative_error(Array(op * x), Array(forward_reference)) < 1.0f-4
                    # Initial adjoints reuse complete maps in readout mode;
                    # their cleanup must leave the normal worker maps alive.
                    @test per_readout_relative_error(Array(N * x), Array(normal_reference)) < 1.0f-4
                    cached = op.normal_backend.operator
                    close(op)
                    @test cached.state.released
                    @test per_readout_relative_error(Array(op * x), Array(forward_reference)) < 1.0f-4
                    rebuilt = normalOperator(E)
                    @test per_readout_relative_error(Array(rebuilt * x), Array(normal_reference)) < 1.0f-4
                    close(op)
                end
                close(reference_op)
            end
        finally
            AbstractNFFTs.set_active_backend!(previous_backend)
            CUDA.device!(first(gpu_ids))
        end
    end
end
