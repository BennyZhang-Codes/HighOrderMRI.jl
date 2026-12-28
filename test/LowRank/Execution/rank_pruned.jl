struct RankPlanCloseProbe
    devices :: Vector{Int}
end

function Base.close(plan::RankPlanCloseProbe)
    push!(plan.devices, CUDA.deviceid(CUDA.device()))
    length(plan.devices) == 1 && error("first plan failed to close")
    return nothing
end


@testset "rank-sharded pruned CUDA execution" begin
    if test_enabled("PRUNED_NORMAL")
        gpus = test_gpus("0,1,2")
        options = (; fft=:vkfft_pruned, native_ptx=ENV["HIGHORDERMRI_NATIVE_PTX"],
            vkfft_library=ENV["HIGHORDERMRI_VKFFT_LIBRARY"])
        ext = Base.get_extension(HighOrderMRI, :HighOrderMRINonuniformFFTsExt)
        ptx = read(options.native_ptx, String)
        packed = occursin("rank_gather4_q_packed", ptx) && occursin("rank_output216_q_packed", ptx)
        previous = AbstractNFFTs.active_backend()
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            CUDA.device!(first(gpus))
            @testset "Cleanup visits every GPU and preserves setup errors" begin
                visited = Int[]
                plans = [RankPlanCloseProbe(visited) for _ in gpus]
                @test_throws CompositeException HighOrderMRI.release_rank_plans!(plans, gpus)
                @test visited == gpus
                empty!(visited)
                @test_logs (:warn, r"Failed to release unused rank plans") begin
                    @test_throws "basis rejected" try
                        error("basis rejected")
                    finally
                        HighOrderMRI.release_rank_plans!(plans, gpus; setup_failed=true)
                    end
                end
                @test visited == gpus
            end
            rng = Random.Xoshiro(4318)
            dims = (17, 16, 15)
            ns, nd, nc = 151, 3, 9
            @testset "source bitmap and fallback" begin
                sizes = (24, 20, 18)
                maps = map((n,k) -> mod.((0:n-1) .- (n÷2), k) .+ 1, dims, sizes)
                pixels = Int32[1, 32, 33, 35, prod(dims)]
                words = ext.rank_bitmap(CuArray(pixels), maps, sizes)
                try
                    host = Array(words)
                    @test host[1] == 0x80000001
                    @test host[2] == ((UInt64(2) << 32) | UInt64(5))
                    @test host[end-1] == ((UInt64(4) << 32) | (UInt64(1) << ((prod(dims)-1) % 32)))
                finally
                    CUDA.unsafe_free!(words)
                end
                @test isnothing(ext.rank_bitmap(CuArray(reverse(pixels)), maps, sizes))
                @test isnothing(ext.rank_bitmap(CuArray(Int32[1, 1]), maps, sizes))
                @test isnothing(ext.rank_bitmap(CuArray(Int32[-2, -1]), maps, sizes))
                maps[2][1] += 1
                @test isnothing(ext.rank_bitmap(CuArray(pixels), maps, sizes))
            end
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
                settings = (; fieldmap, mask, csm, gpus, arrayType=CuArray,
                    method=:direct_shared, strategy=:global, policy=:weighted_cur, epsilon_H=0.01,
                    adaptive_options=(; time_samples=48, space_samples=64, fixed_rank=6, spatial_storage=storage),
                    normal_sample_batch_size=ns*nd, normal_options=options)
                @test_throws ArgumentError HighOrderLowRankOp(grid, k, times; settings..., normal_sample_batch_size=ns*nd-1)
                op = HighOrderLowRankOp(grid, k, times; settings..., normal_distribution=:rank)
                @test !haskey(op.normal_backend.options, :schedule)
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
                    @test all(e -> !e.packed_origins && isnothing(e.bitmap), executions)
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
                    native = first(executions).native_module
                    @test last(ext.rank_kernels(native, true, (1024, 24, 16))) == packed
                    @test !last(ext.rank_kernels(native, true, (24, 16, 1025)))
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
                    close(op)
                    # Keep Q/S fixed. Coil 9 reuses the first slot a second time
                    # and leaves the final window with only one active coil.
                    @testset "$schedule" for schedule in (:balanced, :coil_rank, :coil_rank_compact)
                        op.normal_backend.options = (; options..., schedule)
                        if schedule === :coil_rank && storage === :packed24
                            # Reject failed setup before retrying on the same parent.
                            op.normal_backend.options = (; options..., schedule, native_ptx=@__FILE__)
                            @test_throws HighOrderMRI.DistributedGPUWorkerError normalOperator(op, abs2.(w))
                            @test op.normal_backend.operator === nothing
                            op.normal_backend.options = (; options..., schedule)
                        end
                        # The first upload uses every slot on a separate stream.
                        @test Array(op'*CuArray(data)) ≈ backward rtol=1e-5
                        @test Array(op*x) ≈ expected rtol=1e-5
                        @test_throws ArgumentError HighOrderMRI.rank_shared_adjoint!(rhs, op, data; weighted_rhs=true)
                        @test Array(op.normal_backend.operator*x) ≈ Array(ref'*CuArray(expected)) rtol=1e-5
                        N = normalOperator(op, abs2.(w))
                        owned = op.normal_backend.operator.state
                        @test all(s -> !isnothing(s.execution.bitmap), owned.shards)
                        @test all(s -> s.execution.packed_origins == packed, owned.shards)
                        @test all(s -> isempty(s.workspace.k_weighted) == packed, owned.shards)
                        @test all(s -> isnothing(s.execution.origins) == packed, owned.shards)
                        @test owned.primary_input === owned.primary_sum
                        @test all(s -> isempty(s.mask_idx) && isempty(s.sqrt_weights), owned.shards)
                        @test_throws ArgumentError normalOperator(op, ones(Float32, ns*nd))
                        @test_throws ArgumentError HighOrderMRI.rank_shared_adjoint!(rhs, op, data; sqrt_weights=w, weighted_rhs=true)
                        HighOrderMRI.rank_shared_adjoint!(rhs, op, data; weighted_rhs=true)
                        @test Array(rhs) ≈ Array(ref'*CuArray(weights .* data)) rtol=1e-5
                        @test all(s -> isempty(s.sqrt_weights), owned.shards)
                        @test Array(op'*CuArray(data)) ≈ backward rtol=1e-5
                        @test N*x ≈ oracle rtol=1e-5
                        @test real(dot(x, N*x)) ≈ sum(weights .* abs2.(expected)) rtol=1e-5
                        HighOrderMRI.rank_shared_adjoint!(rhs, op, data; sqrt_weights=w)
                        @test Array(rhs) ≈ Array(ref'*CuArray(weights .* data)) rtol=1e-5
                        @test all(iszero, Array(op'*CuArray(zero(data))))
                        @test Array(op*x) ≈ expected rtol=1e-5
                        @test N*x ≈ oracle rtol=1e-5
                        gpu_signal = CuVector{ComplexF32}(undef, length(expected))
                        mul!(gpu_signal, op, x)
                        @test all(iszero, Array(op*zero(x)))
                        @test Array(gpu_signal) ≈ expected rtol=1e-5
                        HighOrderMRI.rank_shared_adjoint!(rhs, op, data; sqrt_weights=zero(w))
                        @test all(iszero, Array(rhs))
                        @test Array(op'*CuArray(data)) ≈ backward rtol=1e-5
                        if storage === :packed24 && schedule === :coil_rank_compact
                            params = Dict{Symbol,Any}(:solver=>HighOrderMRI.CGNR, :iterations=>3,
                                :reg=>HighOrderMRI.L2Regularization(0.05f0), :reconSize=>dims)
                            # A strided GPU destination must finish reading pinned
                            # output before the next four-coil window reuses it.
                            out = CUDA.zeros(ComplexF32, 2length(expected))
                            mul!(@view(out[1:2:end]), op, x)
                            @test Array(out)[1:2:end] ≈ expected rtol=1e-5
                            @test all(iszero, Array(out)[2:2:end])
                            # Fail one download while other workers still have
                            # transfers queued, then reuse the same pipeline.
                            partial = owned.pipeline.partial[1]
                            saved = partial[1]
                            try
                                partial[1] = ComplexF32[]
                                @test_throws HighOrderMRI.DistributedGPUWorkerError op*x
                            finally
                                partial[1] = saved
                            end
                            @test Array(op*x) ≈ expected rtol=1e-5
                            host = reshape(copy(data), ns*nd, nc)
                            CUDA.device!(last(gpus))
                            image = recon_HOOp(op, host, w, params; release_backend=false)
                            @test vec(host) == data
                            @test op.normal_backend.operator.state === owned
                            @test CUDA.deviceid(CUDA.device()) == first(gpus)
                            gpu_image = recon_HOOp(op, CuArray(host), CuArray(w), params; release_backend=false)
                            @test image ≈ gpu_image rtol=1f-5
                            @test op.normal_backend.operator.state === owned
                            @test op.normal_backend.weights2 == abs2.(w)
                            reference = recon_HOOp(ref, CuArray(host), CuArray(w), params)
                            @test image ≈ reference rtol=1f-5
                            @test_throws DimensionMismatch recon_HOOp(op, host, w[2:end], params; release_backend=false)
                        end
                        pipe = owned.pipeline
                        @test !isempty(pipe.buffers)
                        @test all(s -> s.execution.fused && s.q !== op.q, owned.shards)
                        @test all(s -> size(s.csm, 2) == 0, owned.shards)
                        jobs = [worker.task for worker in owned.workers]
                        close(op)
                        close(op)
                        @test owned.released && all(istaskdone, jobs)
                        @test isempty(pipe.buffers) && isempty(pipe.workers)
                        @test_throws ErrorException N*x
                    end
                    @testset "Default pruned execution" begin
                        auto = HighOrderLowRankOp(grid, k, times; settings...)
                        try
                            @test auto.normal_backend.distribution === :rank
                            @test auto.normal_backend.options.schedule === :coil_rank
                            normal = normalOperator(auto, abs2.(w))
                            state = auto.normal_backend.operator.state
                            @test state.schedule == HighOrderMRI.rank_shared_schedule(6, nc, length(state.shards), :coil_rank)
                            @test Array(auto*x) ≈ expected rtol=1e-5
                            @test normal*x ≈ oracle rtol=1e-5
                            HighOrderMRI.rank_shared_adjoint!(rhs, auto, data; weighted_rhs=true)
                            @test Array(rhs) ≈ Array(ref'*CuArray(weights .* data)) rtol=1e-5
                            pipeline = state.pipeline
                            close(auto)
                            @test state.released && isempty(pipeline.buffers) && isempty(pipeline.workers)
                        finally
                            close(auto)
                        end
                    end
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
