@testset "optional normal execution configuration" begin
    @test isempty(HighOrderMRI.HighOrderNormalBackend(:single, [0], false, nothing, nothing).options)
    @test isempty(
        HighOrderMRI.HighOrderNormalBackend(:channel, [0, 1], false, nothing, nothing, 100, 0, :batched, 8).options,
    )
    @test HighOrderMRI.validate_highorder_normal_options(:standard, (;)) === nothing
    @test HighOrderMRI.validate_highorder_normal_options(:batched, (fft=:cufft,)) === nothing
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard, (fft=:vkfft_pruned,))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched, (fft=:unknown,))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched, (unknown=true,))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched, (fft=:vkfft_pruned,))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(
        :batched,
        (fft=:cufft, coefficient_cache_bytes=0),
    )
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(
        :batched,
        (native_ptx="unused.ptx",),
    )
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(
        :batched,
        (vkfft_library="unused.so",),
    )
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(
        :batched,
        (coefficient_cache_bytes=0,),
    )
    # Option parsing checks paths without loading native code on CPU.
    rank = (; fft=:vkfft_pruned, native_ptx=@__FILE__, vkfft_library=@__FILE__)
    @test HighOrderMRI.validate_highorder_normal_options(:standard, rank, :rank) === nothing
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard, rank, :channel)
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(
        :standard,
        (; fft=:cufft),
        :rank,
    )
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(
        :standard,
        (; fft=:vkfft_pruned),
        :rank,
    )
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard,
        merge(rank, (; coefficient_cache_bytes=1)), :rank)
    for schedule in (:balanced, :coil_rank, :coil_rank_compact)
        opt = (; rank..., schedule)
        @test HighOrderMRI.validate_highorder_normal_options(:standard, opt, :rank) === nothing
        @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched, opt, :channel)
    end
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard,
        (; rank..., schedule=:unknown), :rank)
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard,
        (; schedule=:balanced), :rank)
    dims = (16, 16, 12)
    @test HighOrderMRI.validate_rank_pruned(Float32, dims, 101, 101) === nothing
    @test_throws ArgumentError HighOrderMRI.validate_rank_pruned(Float32, dims, 101, 100)
    @test_throws ArgumentError HighOrderMRI.validate_rank_pruned(Float32, (16, 16), 101, 101)
    @test_throws ArgumentError HighOrderMRI.validate_rank_pruned(Float32, (16, 16, 1), 101, 101)
    @test_throws ArgumentError HighOrderMRI.validate_rank_pruned(Float64, dims, 101, 101)

    opts = (; fft=:vkfft_pruned, native_ptx=@__FILE__, vkfft_library=@__FILE__, channel_storage=:local)
    @test_throws ArgumentError HighOrderMRI.prepare_highorder_batched_workspace(
        nothing, 101, Int32[], dims, 4; options=opts)
    validate = HighOrderMRI.validate_highorder_normal_options
    @test validate(:batched, opts, :channel, 4) === nothing
    @test_throws ArgumentError validate(:batched, opts, :single, 4)
    @test_throws ArgumentError validate(:standard, opts, :rank, 4)
    @test_throws ArgumentError validate(:batched, (; opts..., channel_storage=:invalid), :channel, 4)
    @test_throws ArgumentError validate(:batched, (; opts..., fft=:cufft), :channel, 4)
    @test_throws ArgumentError validate(:batched, (; opts..., gather=:invalid), :channel, 4)
    cooperative = (; opts..., gather=:cooperative)
    @test validate(:batched, cooperative, :channel, 4) === nothing
    @test_throws ArgumentError validate(:batched, cooperative, :channel, 8)
    @test_throws ArgumentError validate(
        :batched,
        Base.structdiff(cooperative, (; channel_storage=:local)),
        :channel,
        4,
    )
end

@testset "experimental pruned CUDA normal" begin
    if test_enabled("PRUNED_NORMAL")
        extension = Base.get_extension(HighOrderMRI, :HighOrderMRINonuniformFFTsExt)
        gpu_ids = test_gpus("0,1,2")
        options = (fft=:vkfft_pruned, native_ptx=ENV["HIGHORDERMRI_NATIVE_PTX"],
            vkfft_library=ENV["HIGHORDERMRI_VKFFT_LIBRARY"], coefficient_cache_bytes=1<<30)
        previous = AbstractNFFTs.active_backend()
        try
            CUDA.device!(first(gpu_ids))
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            @testset "native index limits before allocation" begin
                plan = (data=(us=(zeros(ComplexF32, 1, 1, 1),),),)
                chunks = zeros(Int32, 0, 4)
                @test_throws DimensionMismatch extension.pruned_batched_plan(plan,
                    ones(Int32, 1, 3), nothing, Int32[1], chunks, Int32[], (1, 1, 1), options, Val(2);
                    origins=UInt16[])
                nt = Int(typemax(Int32))÷18+1
                @test_throws ArgumentError extension.pruned_batched_plan(plan,
                    reshape(1:3nt, nt, 3), nothing, Int32[], chunks, Int32[], (1, 1, 1), options, Val(2))
                entries = Int(typemax(Int32))÷12+1
                budget = merge(options, (coefficient_cache_bytes=typemax(Int),))
                @test_throws ArgumentError extension.pruned_batched_plan(plan,
                    reshape(1:3, 1, 3), nothing, 1:entries, chunks, Int32[], (1, 1, 1), budget, Val(2))
            end
            @testset "failed coefficient setup preserves borrowed arrays" begin
                # Disjoint gaps fail validation after the coefficient and image kernels.
                index_map = ntuple(_ -> CuArray(Int32[1, 3]), 3)
                plan = (; data=(us=(zeros(ComplexF32, 8, 8, 8),),), index_map)
                ids = Int32[1]
                borrowed = CuArray(ids)
                windows = CUDA.ones(Float32, 1, 6, 3)
                for point_ids in (borrowed, nothing)
                    @test_throws "one padding interval per axis" extension.pruned_batched_plan(
                        plan, ones(Int32, 1, 3), windows, ids, ones(Int32, 1, 4), CuArray(ids),
                        (2, 2, 2), options, Val(2); point_ids)
                end
                @test Array(borrowed) == ids
                @test all(isone, Array(windows))
            end
            @testset "pruned FFT against independent FP64 sum" begin
                for dims in ((11, 9, 7), (12, 10, 8))
                    rng = MersenneTwister(3719)
                    batch = 3
                    host = randn(rng, ComplexF32, dims..., batch)
                    left = div.(dims, 3)
                    right = left .+ 2
                    keep = map(CartesianIndices(dims)) do I
                        all(d -> !(left[d] <= I[d]-1 < right[d]), 1:3)
                    end
                    coordinates = hcat([collect(Tuple(I)) .- 1 for I in CartesianIndices(dims)]...)
                    E = cis.(-2π .* (transpose(Float64.(coordinates) ./ collect(dims))*Float64.(coordinates)))
                    buffer = CuArray(host)
                    plan = extension.PrunedFFTPlan(buffer, options.vkfft_library, left, right)
                    try
                        for direction in (-1, 1)
                            input = direction==1 ? host .* keep : host
                            copyto!(buffer, input)
                            extension.PrunedFFTTransform(plan, Int32(direction))*buffer
                            expected = (direction==-1 ? E : conj.(E))*reshape(ComplexF64.(input), :, batch)
                            actual = reshape(ComplexF64.(Array(buffer)), :, batch)
                            rows = direction==-1 ? vec(keep) : trues(prod(dims))
                            @test norm(actual[rows, :]-expected[rows, :])/norm(expected[rows, :]) < 3e-6
                        end
                        if length(gpu_ids) > 1
                            CUDA.device!(last(gpu_ids))
                            try
                                @test_throws ArgumentError extension.PrunedFFTTransform(plan, Int32(1))*buffer
                                close(plan)
                                @test CUDA.deviceid(CUDA.device()) == last(gpu_ids)
                            finally
                                CUDA.device!(first(gpu_ids))
                            end
                        end
                    finally
                        close(plan)
                    end
                    close(plan)
                    @test plan.handle == C_NULL
                    @test plan.library == C_NULL
                    @test_throws ErrorException extension.PrunedFFTTransform(plan, Int32(1))*buffer
                end
            end
            cases = (((9, 11, 6), [first(gpu_ids)], 2, 0),
                ((9, 11, 6), [first(gpu_ids)], 4, 1<<30),
                ((17, 19, 22), [first(gpu_ids)], 8, 1<<30),
                ((9, 11, 6), gpu_ids, 8, 0),
                ((18, 16, 14), gpu_ids, 4, 1<<30),
                ((18, 16, 14), gpu_ids, 2, 1<<30))
            for (dims, devices, batch, budget) in cases
                @testset "$dims / $(length(devices)) GPUs / batch $batch / cache $budget" begin
                    CUDA.device!(first(devices))
                    rng = MersenneTwister(91237)
                    ns, nd, nc = 67, 3, 5
                    grid = Grid(dims..., 0.001f0, 0.001f0, 0.001f0)
                    mask = trues(dims)
                    mask[1:13:end] .= false
                    fieldmap = reshape(collect(range(-90.0f0, 90.0f0; length=prod(dims))), dims)
                    csm = randn(rng, ComplexF32, dims..., nc)
                    csm[:, :, :, nc] .= 0
                    k = 0.01f0 .* randn(rng, Float32, 16, ns, nd)
                    k[2:4, :, :] .*= 60000.0f0
                    times = reshape(collect(range(0.01f0, 0.014f0; length=ns*nd)), ns, nd)
                    concomitant = 1000.0f0 .* randn(rng, Float32, 4, ns, nd)
                    selected = merge(options, (coefficient_cache_bytes=budget,))
                    op = HighOrderLowRankOp(grid, k, times; fieldmap, csm, mask, concomitant,
                        arrayType=CuArray, gpus=devices, L_rank=6, rsvd_oversample=3,
                        rsvd_distribution=:single, rsvd_finalize=:gram, rsvd_seed=13,
                        normal_method=:batched, normal_coil_batch_size=batch, normal_options=selected,
                        normal_distribution=length(devices)==1 ? :single : :channel)
                    try
                        x = CuArray(randn(rng, ComplexF32, prod(dims)))
                        signal = CuArray(randn(rng, ComplexF32, ns*nd*nc))
                        w = ComplexF32.(rand(rng, 0:16, ns*nd) ./ 16, rand(rng, 0:16, ns*nd) ./ 16)
                        w[1:7:end] .= 0
                        D = abs2.(w)
                        forward = op*x
                        reference_adjoint = op'*signal
                        reference = op'*(forward .* CuArray(repeat(D, nc)))
                        N = normalOperator(op, CuArray(D))
                        actual = N*x
                        @test norm(actual-reference)/norm(reference) < 3.0f-5
                        @test norm(op'*signal-reference_adjoint)/norm(reference_adjoint) < 3.0f-5
                        W = WeightingOp(ComplexF32; weights=CuArray(w), rep=nc)
                        @test norm(normalOperator(∘(W, op))*x-reference)/norm(reference) < 3.0f-5
                        @test abs(dot(forward, signal)-dot(x, op'*signal))/max(
                            abs(dot(forward, signal)),
                            abs(dot(x, op'*signal)),
                        ) < 3.0f-5
                        @test all(iszero, Array(actual)[.!vec(mask)])
                        backend = op.normal_backend.operator
                        executions = [s.batched_workspace.execution for s in backend.state.shards]
                        @test all(e -> (e.coefficient_cache_bytes>0)==(budget>0), executions)
                        masked = Array(x)[findall(vec(mask))]
                        host_forward = reshape(Array(forward), ns*nd, nc)
                        errors = Vector{Float64}(undef, length(backend.state.workers))
                        HighOrderMRI.run_on_workers!(errors, backend.state.workers) do i
                            shard = backend.state.shards[i]
                            out = CUDA.zeros(ComplexF32, ns*nd, length(shard.channels))
                            HighOrderMRI.highorder_batched_forward!(
                                out,
                                shard.batched_workspace,
                                CuArray(masked),
                            )
                            expected = host_forward[:, shard.channels]
                            norm(Array(out)-expected)/max(norm(expected), eps(Float32))
                        end
                        @test maximum(errors) < 3e-5
                        close(op)
                        @test backend.state.released
                        @test all(
                            e -> e.released && e.fft.handle==C_NULL && e.fft.library==C_NULL,
                            executions,
                        )
                        @test norm(op*x-forward)/norm(forward) < 3.0f-5
                        @test norm(normalOperator(op, CuArray(D))*x-actual)/norm(actual) < 3.0f-5
                        close(op)
                        @test iszero(norm(normalOperator(op, CUDA.zeros(Float32, ns*nd))*x))
                    finally
                        close(op)
                    end
                end
            end
            @testset "failed native setup releases resources and preserves parent" begin
                CUDA.device!(first(gpu_ids))
                dims = (9, 11, 6)
                rng = MersenneTwister(9171)
                grid = Grid(dims..., 0.001f0, 0.001f0, 0.001f0)
                k = 0.01f0 .* randn(rng, Float32, 16, 67, 3)
                times = reshape(collect(range(0.01f0, 0.014f0; length=67*3)), 67, 3)
                csm = randn(rng, ComplexF32, dims..., 5)
                op = HighOrderLowRankOp(grid, k, times; csm, arrayType=CuArray, gpus=gpu_ids,
                    L_rank=6, rsvd_oversample=3, rsvd_distribution=:single, rsvd_finalize=:gram,
                    rsvd_seed=13,
                    normal_method=:batched, normal_coil_batch_size=8, normal_options=options,
                    normal_distribution=:channel)
                try
                    x = CuArray(randn(rng, ComplexF32, prod(dims)))
                    forward = copy(op*x)
                    D = CUDA.ones(Float32, 67*3)
                    expected = copy(op'*forward)
                    mktemp() do path, io
                        write(io, "invalid PTX for setup cleanup test\n")
                        close(io)
                        op.normal_backend.options = merge(options, (native_ptx=path,))
                        @test_throws HighOrderMRI.DistributedGPUWorkerError normalOperator(op, D)
                        @test op.normal_backend.operator === nothing
                    end
                    GC.gc(true)
                    @test !any(p -> occursin(basename(options.vkfft_library), p), Libdl.dllist())
                    @test norm(op*x-forward)/norm(forward) < 3.0f-5
                    op.normal_backend.options = options
                    @test norm(normalOperator(op, D)*x-expected)/norm(expected) < 3.0f-5
                finally
                    close(op)
                end
                GC.gc(true)
                @test !any(p -> occursin(basename(options.vkfft_library), p), Libdl.dllist())
            end
        finally
            AbstractNFFTs.set_active_backend!(previous)
            CUDA.device!(first(gpu_ids))
        end
    end
end

# Can also run with NonuniformFFTs loaded on a host without a GPU.
if !isnothing(Base.get_extension(HighOrderMRI, :HighOrderMRINonuniformFFTsExt))
    struct PrunedReleaseProbe
        release::Function
    end
    Base.close(probe::PrunedReleaseProbe) = probe.release()
    CUDA.unsafe_free!(probe::PrunedReleaseProbe) = probe.release()

    @testset "pruned cleanup after release errors" begin
        ext = Base.get_extension(HighOrderMRI, :HighOrderMRINonuniformFFTsExt)
        released = Symbol[]
        fft = PrunedReleaseProbe(() -> error("FFT close failed"))
        native_module = finalizer(_ -> push!(released, :module), Ref(0))
        point_table = (records=PrunedReleaseProbe(() -> error("record release failed")),
            tiles=PrunedReleaseProbe(() -> push!(released, :tiles)))
        buffer = PrunedReleaseProbe(() -> push!(released, :buffer))
        @test_throws CompositeException ext.release_pruned_resources!(nothing, buffer;
            fft, native_module, point_table)
        finalize(native_module)
        @test released == [:module, :tiles, :buffer]

        empty!(released)
        @test_throws "FFT close failed" ext.release_pruned_resources!(buffer; fft)
        @test released == [:buffer]

        empty!(released)
        @test_logs (:warn, r"Failed to release a pruned FFT resource") begin
            @test_throws "setup failed" try
                error("setup failed")
            catch
                ext.release_pruned_resources!(buffer; fft, setup_failed=true)
                rethrow()
            end
        end
        @test released == [:buffer]
    end
end
