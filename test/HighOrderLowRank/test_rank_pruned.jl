@testset "rank-sharded pruned CUDA execution" begin
    if get(ENV, "HIGHORDERMRI_TEST_PRUNED_NORMAL", "false") == "true"
        @eval import NonuniformFFTs, Libdl
        gpus = parse.(Int, split(get(ENV, "HIGHORDERMRI_TEST_GPUS", "0,1,2"), ','))
        options = (; fft=:vkfft_pruned, native_ptx=ENV["HIGHORDERMRI_NATIVE_PTX"],
            vkfft_library=ENV["HIGHORDERMRI_VKFFT_LIBRARY"])
        previous = AbstractNFFTs.active_backend()
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            CUDA.device!(first(gpus))
            rng = Random.Xoshiro(4318)
            dims = (17, 16, 15)
            ns, nd, nc = 151, 3, 5
            grid = Grid(dims..., 0.001f0, 0.001f0, 0.001f0)
            k = 0.01f0 .* randn(rng, Float32, 9, ns, nd)
            k[2:4, :, :] .= 1000f0 .* (rand(rng, Float32, 3, ns, nd) .- 0.5f0)
            # One bin spans several blocks. The remaining samples include tile tails.
            k[2:4, 1:87, :] .= 0
            times = reshape(collect(range(0f0, 0.003f0; length=ns*nd)), ns, nd)
            mask = trues(dims)
            mask[1:13:end] .= false
            fieldmap = reshape(collect(range(-75f0, 75f0; length=prod(dims))), dims)
            csm = randn(rng, ComplexF32, dims..., nc)
            x = CuArray(randn(rng, ComplexF32, prod(dims)))
            data = randn(rng, ComplexF32, ns*nd*nc)
            w = randn(rng, ComplexF32, ns*nd)
            w[1:7:end] .= 0
            weights = repeat(abs2.(w), nc)
            λ = 0.01f0
            @testset "$storage" for storage in (:dense, :packed24)
                op = HighOrderLowRankOp(grid, k, times; fieldmap, mask, csm, gpus, arrayType=CuArray,
                    method=:direct_shared, strategy=:global, policy=:weighted_cur, epsilon_H=0.01,
                    adaptive_options=(; time_samples=48, space_samples=64, fixed_rank=6, spatial_storage=storage),
                    normal_distribution=:rank, normal_sample_batch_size=ns*nd, normal_options=options)
                # Reuse the same rounded factors and folded phase in the standard operator.
                ref = HighOrderMRI.rank_shared_operator(op.q, op.basis, op.csm, op.mask_idx,
                    op.nfft_traj, dims, op.L; gpus, sample_batch_size=ns*nd)
                try
                    if storage === :packed24
                        mktemp() do path, io
                            write(io, "invalid PTX for rank setup cleanup test\n")
                            close(io)
                            # Fail before and after allocating the point table, then retry.
                            for invalid in ((; native_ptx=path), (; vkfft_library=path))
                                op.normal_backend.options = merge(options, invalid)
                                @test_throws HighOrderMRI.DistributedGPUWorkerError normalOperator(op, abs2.(w))
                                @test op.normal_backend.operator === nothing
                            end
                        end
                        @test !any(p -> occursin(basename(options.vkfft_library), p), Libdl.dllist())
                        op.normal_backend.options = options
                        # All workers own a valid plan before the coordinator selects its device.
                        op.normal_backend.primary_gpu = length(CUDA.devices())
                        try
                            @test_throws CUDA.CuError normalOperator(op, abs2.(w))
                            @test op.normal_backend.operator === nothing
                            @test !any(p -> occursin(basename(options.vkfft_library), p), Libdl.dllist())
                        finally
                            op.normal_backend.primary_gpu = first(gpus)
                        end
                    end
                    # Initialize through forward before attaching nonuniform normal weights.
                    forward = Array(op*x)
                    backward = Array(op'*CuArray(data))
                    expected = Array(ref*x)
                    @test forward ≈ expected rtol=1e-5
                    @test backward ≈ Array(ref'*CuArray(data)) rtol=1e-5
                    @test all(iszero, backward[.!vec(mask)])
                    @test abs(dot(forward, data) - dot(Array(x), backward)) <
                        1e-5 * (norm(forward)*norm(data) + norm(x)*norm(backward))
                    rhs = similar(x)
                    HighOrderMRI.rank_shared_adjoint!(rhs, op, data; sqrt_weights=w)
                    @test Array(rhs) ≈ Array(ref'*CuArray(weights .* data)) rtol=1e-5
                    normal = normalOperator(op, abs2.(w))
                    actual = normal*x
                    oracle = ref'*CuArray(weights .* expected)
                    @test actual + λ*x ≈ oracle + λ*x rtol=1e-5
                    @test dot(x, actual) ≈ sum(weights .* abs2.(forward)) rtol=1e-5
                    @test real(dot(x, actual)) > 0
                    state = op.normal_backend.operator.state
                    executions = [s.execution for s in state.shards]
                    @test length(executions) == min(length(gpus), nc)
                    @test size(first(executions).records) == (20, ns*nd)
                    tiles = Array(first(executions).tiles)
                    @test maximum(t -> t[2]-t[1], tiles) == 256
                    @test sum(t -> t[2]-t[1], tiles) == ns*nd
                    @test all(s -> isnothing(s.execution), ref.normal_backend.operator.state.shards)
                    @test all(s -> isempty(s.workspace.grid_forward) && isempty(s.workspace.grid_adjoint), state.shards)
                    aliases = Vector{Bool}(undef, length(state.workers))
                    HighOrderMRI.run_on_workers!(aliases, state.workers) do i
                        shard = state.shards[i]
                        pointer(shard.execution.buffer) == pointer(only(shard.nfftplan.p.data.us))
                    end
                    @test all(aliases)
                    tasks = [worker.task for worker in state.workers]
                    close(normal)
                    @test !state.released
                    CUDA.device!(last(gpus))
                    close(op)
                    close(op)
                    @test state.released && op.normal_backend.operator === nothing
                    @test all(istaskdone, tasks)
                    @test all(isempty, (state.workers, state.shards, state.weights2, state.host_input,
                        state.host_coil, state.host_signal, state.host_signals, state.host_outputs))
                    @test all(e -> e.released && e.fft.handle == C_NULL && e.fft.library == C_NULL, executions)
                    @test_throws ErrorException normal*x
                    CUDA.device!(first(gpus))
                    @test normalOperator(op, abs2.(w))*x ≈ oracle rtol=1e-5
                finally
                    close(op)
                    close(ref)
                end
            end
        finally
            AbstractNFFTs.set_active_backend!(previous)
            CUDA.device!(first(gpus))
        end
    end
end
