@testset "Q/Z regenerated spatial factors" begin
    data = per_readout_test_problem()
    @test_throws ArgumentError HighOrderLowRankOp(data.grid, data.kspha, data.times;
        per_readout_storage=:regenerate)
    @test_throws ArgumentError HighOrderLowRankOp(data.grid, data.kspha, data.times;
        per_readout_host_cache_bytes=-1)

    if test_enabled("MULTIGPU_NORMAL")
        gpu_ids = test_gpus()
        previous_backend = AbstractNFFTs.active_backend()
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            CUDA.device!(first(gpu_ids))
            @testset "nZ=$nZ, nDyn=$nDyn" for nZ in (1, 10), nDyn in (1, 7)
                data = per_readout_test_problem(; nZ, nDyn)
                common = (; fieldmap=data.fieldmap, csm=data.csm, mask=data.mask,
                    arrayType=CuArray, gpus=gpu_ids, L_rank=2, rsvd_oversample=2,
                    rsvd_seed=2026, rsvd_finalize=:gram, rsvd_backend=:kernel,
                    rsvd_distribution=:voxel, method=:per_readout)
                reference = HighOrderLowRankOp(data.grid, data.kspha, data.times; common...,
                    per_readout_storage=:cpu)
                x = CuArray(data.x)
                y = CUDA.randn(ComplexF32, size(reference, 1))
                forward = reference*x
                backward = adjoint(reference)*y
                weights = CuArray(ComplexF32.(range(0.5, 1; length=size(data.times, 1)*nDyn)))
                normal_reference = adjoint(reference)*(forward .* repeat(abs2.(weights), reference.nCha))
                block_bytes = size(reference.basis, 1)*2*sizeof(ComplexF32)
                for capacity in (1, 2, 5), host_blocks in (0, 2)
                    @testset "capacity=$capacity, host_blocks=$host_blocks" begin
                        budget = host_blocks*block_bytes + block_bytes÷2
                        op = HighOrderLowRankOp(data.grid, data.kspha, data.times; common...,
                            per_readout_storage=:regenerate, per_readout_cache_size=capacity,
                            per_readout_host_cache_bytes=budget, normal_distribution=:readout)
                        try
                            source = op.basis
                            @test source isa HighOrderMRI.RegeneratedSpatialBasis{Float32}
                            @test size(source)==size(reference.basis)
                            @test size(source.Q)==(size(data.times, 1), 4, nDyn)
                            @test sizeof(source.host_basis)<=budget
                            @test count(!iszero, source.host_slot)==min(host_blocks, nDyn)
                            @test Array(op.q)==Array(reference.q)
                            @test_throws ArgumentError Array(source)
                            cache = op.readout_cache
                            for _ = 1:2, dyn = 1:nDyn
                                HighOrderMRI.prefetch_readout!(cache, dyn)
                                slot = HighOrderMRI.acquire_readout!(cache, dyn)
                                actual = Array(cache.basis[slot])
                                expected = reference.basis[:, ((dyn-1)*2+1):(dyn*2)]
                                @test per_readout_relative_error(actual, expected)<2.0f-6
                                HighOrderMRI.finish_readout!(cache, dyn)
                            end
                            stats = HighOrderMRI.per_readout_cache_stats(cache)
                            if host_blocks==0
                                @test stats.generated_readouts>=nDyn
                                @test stats.transfers==0
                            else
                                @test stats.host_cache_hits>0
                            end
                            @test per_readout_relative_error(Array(op*x), Array(forward))<1.0f-4
                            @test per_readout_relative_error(Array(adjoint(op)*y), Array(backward))<1.0f-4
                            N = normalOperator(WeightingOp(ComplexF32; weights, rep=op.nCha) ∘ op)
                            for _ = 1:2
                                @test per_readout_relative_error(Array(N*x), Array(normal_reference))<1.0f-4
                            end
                            @test per_readout_relative_error(Array(adjoint(op)*y), Array(backward))<1.0f-4
                            generators = [op.readout_cache.generator;
                                [s.readout_cache.generator for s in op.normal_backend.operator.state.shards]]
                            close(op)
                            @test all(g.released && istaskdone(g.worker.task) for g in generators)
                            @test per_readout_relative_error(Array(op*x), Array(forward))<1.0f-4
                        finally
                            close(op)
                        end
                    end
                end
                close(reference)
            end
            @testset "single/channel normal and producer error recovery" begin
                data = per_readout_test_problem(; nDyn=7)
                common = (; fieldmap=data.fieldmap, csm=data.csm, mask=data.mask,
                    arrayType=CuArray, gpus=gpu_ids, L_rank=2, rsvd_oversample=2,
                    rsvd_finalize=:gram, rsvd_backend=:kernel, rsvd_distribution=:voxel,
                    method=:per_readout, per_readout_storage=:regenerate,
                    per_readout_cache_size=2)
                reference = HighOrderLowRankOp(data.grid, data.kspha, data.times; common...)
                x = CuArray(data.x)
                expected = adjoint(reference)*(reference*x)
                for mode in (:single, :channel)
                    op = HighOrderLowRankOp(
                        data.grid,
                        data.kspha,
                        data.times;
                        common...,
                        normal_distribution=mode,
                    )
                    try
                        @test per_readout_relative_error(Array(normalOperator(op)*x), Array(expected))<1.0f-4
                        worker = op.readout_cache.generator.worker
                        @test_throws HighOrderMRI.DistributedGPUWorkerError HighOrderMRI.run_on_workers!(
                            Vector{Nothing}(undef, 1), [worker]; phase=:injected_generation_error) do _
                            error("injected generation worker failure")
                        end
                        @test per_readout_relative_error(Array(op*x), Array(reference*x))<1.0f-4
                        if mode === :channel
                            # The cache must also release a stopped producer's buffers.
                            close(worker.jobs)
                            wait(worker.task)
                        end
                    finally
                        close(op)
                    end
                    @test op.readout_cache.generator.released
                    @test_throws ArgumentError CUDA.device(op.readout_cache.generator.Q)
                end
                close(reference)
            end
        finally
            AbstractNFFTs.set_active_backend!(previous_backend)
            CUDA.device!(first(gpu_ids))
        end
    end
end

@testset "regenerated factor precision" begin
    if test_enabled("MULTIGPU_NORMAL")
        gpu_ids = test_gpus()
        CUDA.device!(first(gpu_ids))
        @testset "$FT" for FT in (Float32, Float64)
            rng = Random.Xoshiro(2026)
            nVox, nSam, nDyn, rank, total = 37, 8, 7, 3, 5
            times = repeat(reshape(collect(range(zero(FT), FT(0.002); length=nSam)), :, 1), 1, nDyn)
            field = FT(20) .* randn(rng, FT, nVox)
            bf = FT(0.02) .* randn(rng, FT, nVox, 5)
            kspha = randn(rng, FT, 5, nSam, nDyn)
            source = HighOrderMRI.RegeneratedSpatialBasis(times, field, bf, kspha, rank, total, 0)
            randn!(rng, source.Q)
            randn!(rng, source.Z)
            buffers = [CuMatrix{Complex{FT}}(undef, nVox, rank) for _ = 1:2]
            CUDA.synchronize()
            stream = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
            generator = HighOrderMRI.SpatialFactorGenerator(source, buffers, stream)
            ready = [CuEvent() for _ = 1:2]
            consumed = [CuEvent() for _ = 1:2]
            started = [CuEvent() for _ = 1:2]
            done = [CuEvent() for _ = 1:2]
            used = falses(2)
            try
                for dyn = 1:nDyn
                    slot = mod1(dyn, 2)
                    HighOrderMRI.submit_generated_factor!(generator, slot, dyn, stream,
                        consumed[slot], used[slot], started[slot], done[slot], ready[slot])
                    CUDA.wait(ready[slot], CUDA.stream())
                    actual = Array(buffers[slot])
                    phase = Float64.(times[:, dyn])*transpose(Float64.(field)) +
                          Float64.(source.kspha_t[:, :, dyn])*transpose(Float64.(bf))
                    expected = (adjoint(cis.(2π .* phase))*ComplexF64.(source.Q[:, :, dyn])) *
                             ComplexF64.(source.Z[:, :, dyn])
                    error = norm(actual-expected)/norm(expected)
                    @test error < (FT===Float32 ? 3e-6 : 1e-12)
                    CUDA.record(consumed[slot], CUDA.stream())
                    used[slot]=true
                end
            finally
                CUDA.synchronize(stream)
                CUDA.synchronize()
                close(generator)
                foreach(CUDA.unsafe_free!, buffers)
            end
            close(generator)
            @test istaskdone(generator.worker.task)
            @test generator.released
        end
    end
end
