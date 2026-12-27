@testset "W-CUR rank preparation" begin
    H = HighOrderMRI
    dims = (17, 16, 15)
    ns, nd, nc = 151, 3, 5
    mask = trues(dims)
    mask[1:13:end] .= false
    idx = Int32.(findall(vec(mask)))
    nodes = zeros(Float32, 3, ns, nd)
    if get(ENV, "HIGHORDERMRI_TEST_PRUNED_NORMAL", "false") == "true"
        @eval import NonuniformFFTs
        previous = AbstractNFFTs.active_backend()
        gpus = parse.(Int, split(get(ENV, "HIGHORDERMRI_TEST_GPUS", "0,1,2"), ','))
        opts = (; fft=:vkfft_pruned, native_ptx=ENV["HIGHORDERMRI_NATIVE_PTX"],
            vkfft_library=ENV["HIGHORDERMRI_VKFFT_LIBRARY"], schedule=:coil_rank_compact)
        rng = Xoshiro(4318)
        grid = Grid(dims..., 0.001f0, 0.001f0, 0.001f0)
        k = 0.01f0 .* randn(rng, Float32, 9, ns, nd)
        k[2:4, :, :] .= 1000f0 .* (rand(rng, Float32, 3, ns, nd) .- 0.5f0)
        k[2:4, 1:87, :] .= 0
        times = reshape(collect(range(0f0, 0.003f0; length=ns*nd)), ns, nd)
        fieldmap = reshape(collect(range(-75f0, 75f0; length=prod(dims))), dims)
        csm = randn(rng, ComplexF32, dims..., nc)
        report = Ref{Any}()
        op = ref = nothing
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            CUDA.device!(first(gpus))
            # Simulate an audit rejection after the plans are ready.
            plans = Any[]
            @test_throws ErrorException H.with_rank_plans(nodes, idx, dims, gpus, 2, opts) do pending
                append!(plans, fetch(pending))
                error("rejected basis")
            end
            @test length(plans) == 2
            @test all(w -> w.released && w.fft.handle == C_NULL, plans)
            # The builder's error must survive a simultaneous plan failure.
            invalid = (; opts..., native_ptx=@__FILE__)
            @test_throws "rejected basis" H.with_rank_plans(nodes, idx, dims, gpus, 2, invalid) do pending
                error("rejected basis")
            end
            build(; kwargs...) = HighOrderLowRankOp(grid, k, times; fieldmap, mask, csm, gpus, arrayType=CuArray,
                method=:direct_shared, strategy=:global, policy=:weighted_cur, epsilon_H=0.01,
                adaptive_options=(; time_samples=48, space_samples=64, fixed_rank=6, spatial_storage=:packed24, kwargs...),
                joint_basis_report=report, normal_distribution=:rank, normal_sample_batch_size=ns*nd, normal_options=opts)
            # An explicit builder budget keeps plans lazy and the same Q/S.
            lazy = build(max_memory_bytes=1 << 30)
            try
                @test isnothing(lazy.normal_backend.operator)
                op = build()
                @test op.q == lazy.q
                @test op.basis.payload == lazy.basis.payload && op.basis.scales == lazy.basis.scales
            finally
                close(lazy)
            end
            @test report[].independent_audit_pass
            @test op.normal_backend.operator !== nothing
            state = op.normal_backend.operator.state
            @test all(s -> isnothing(s.nfftplan) && !s.execution.released, state.shards)
            ref = H.rank_shared_operator(op.q, op.basis, op.csm, op.mask_idx,
                op.nfft_traj, dims, op.L; gpus, sample_batch_size=ns*nd)
            x = CuArray(randn(rng, ComplexF32, prod(dims)))
            w = rand(rng, Float32, ns*nd)
            @test normalOperator(op, w)*x ≈ normalOperator(ref, w)*x rtol=1f-5
            close(op)
            @test state.released
            @test normalOperator(op, w)*x ≈ normalOperator(ref, w)*x rtol=1f-5
        finally
            isnothing(op) || close(op)
            isnothing(ref) || close(ref)
            AbstractNFFTs.set_active_backend!(previous)
            CUDA.device!(first(gpus))
        end
    end
end
