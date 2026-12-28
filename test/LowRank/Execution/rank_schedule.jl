@testset "Rank and coil schedules" begin
    plan = HighOrderMRI.rank_shared_schedule
    schedules = (:balanced, :coil_rank, :coil_rank_compact)

    @testset "Automatic distribution" begin
        resolve = HighOrderMRI.lowrank_normal_options
        native = (; fft=:vkfft_pruned)
        gpus = [0, 1, 2]
        @test resolve(:auto, :standard, (;), gpus) == (:single, (;))
        @test resolve(:auto, :batched, native, gpus) == (:single, native)
        @test resolve(:auto, :standard, native, [0]) == (:single, native)
        @test resolve(:auto, :standard, native, gpus) == (:rank, (; native..., schedule=:coil_rank))
        for schedule in schedules
            options = (; native..., schedule)
            @test resolve(:auto, :standard, options, gpus) == (:rank, options)
        end
        @test resolve(:rank, :standard, native, gpus) == (:rank, native)
        @test resolve(:channel, :batched, native, gpus) == (:channel, native)
    end

    @testset "MID76 worker layouts" begin
        b = plan(31, 32, 5, :balanced)
        @test b.ranks == [1:6, 7:13, 14:19, 20:25, 26:31]
        @test b.parties == fill(collect(1:5), 32)
        @test b.local_ranks == repeat([1:6, 1:7, 1:6, 1:6, 1:6], 1, 32)

        c = plan(31, 32, 5, :coil_rank)
        @test c.ranks == [1:6, 7:19, 7:19, 19:31, 19:31]
        @test c.parties == repeat([[1, 2, 4], [1, 3, 5]], 16)
        @test c.local_ranks == repeat(hcat(
            [1:6, 1:13, 1:0, 2:13, 1:0],
            [1:6, 1:0, 1:13, 1:0, 2:13],
            [1:6, 1:12, 1:0, 1:13, 1:0],
            [1:6, 1:0, 1:12, 1:0, 1:13]), 1, 8)

        d = plan(31, 32, 5, :coil_rank_compact)
        @test d.ranks == [1:6, 7:13, 13:19, 19:25, 25:31]
        @test d.parties == b.parties
        @test d.local_ranks == repeat(hcat(
            [1:6, 1:7, 2:7, 2:7, 2:7],
            [1:6, 1:6, 1:7, 2:7, 2:7],
            [1:6, 1:6, 1:6, 1:7, 2:7],
            [1:6, 1:6, 1:6, 1:6, 1:7]), 1, 8)
        for p in (c, d)
            @test vec(sum(length, p.local_ranks[:, 1:4]; dims=2)) == [24, 25, 25, 25, 25]
        end
    end

    @testset "Exact coverage and tail coils" begin
        for (nrank, ncha) in ((1, 1), (4, 7), (7, 6), (19, 9)), nworker in 1:min(nrank, ncha),
            primary_worker in (nworker, nothing), schedule in schedules
            p = plan(nrank, ncha, nworker, schedule; primary_worker)
            @test size(p.local_ranks) == (nworker, ncha)
            @test length(p.ranks) == nworker
            @test length(p.parties) == ncha
            if primary_worker !== nothing
                @test p.ranks[primary_worker] == 1:(nrank ÷ nworker)
            end
            for c in 1:ncha
                @test sort(p.parties[c]) == findall(!isempty, p.local_ranks[:, c])
                @test vcat([p.ranks[i][p.local_ranks[i, c]] for i in p.parties[c]]...) == 1:nrank
            end
        end
        @test_throws ArgumentError plan(5, 4, 0, :balanced)
        @test_throws ArgumentError plan(4, 5, 5, :coil_rank)
        @test_throws ArgumentError plan(5, 4, 5, :coil_rank_compact)
        @test_throws ArgumentError plan(5, 4, 2, :balanced; primary_worker=3)
        @test_throws ArgumentError plan(5, 4, 2, :unknown)
    end

    @testset "Weighted normal with cross-rank terms" begin
        rng = MersenneTwister(76)
        q = randn(rng, ComplexF64, 8, 13)
        basis = randn(rng, ComplexF64, 6, 13)
        csm = randn(rng, ComplexF64, 6, 7)
        x = randn(rng, ComplexF64, 6)
        weights = rand(rng, 8)
        a = q * basis'
        reference = sum(conj.(csm) .* (a' * (weights .* (a * (csm .* x)))); dims=2)
        for schedule in schedules
            p = plan(13, 7, 5, schedule; primary_worker=3)
            y = zeros(ComplexF64, length(x))
            for c in axes(csm, 2)
                blocks = map(p.parties[c]) do i
                    cols = p.ranks[i][p.local_ranks[i, c]]
                    q[:, cols] * basis[:, cols]'
                end
                signal = sum(block * (csm[:, c] .* x) for block in blocks)
                y .+= conj.(csm[:, c]) .* sum(block' * (weights .* signal) for block in blocks)
            end
            @test y ≈ vec(reference)
        end
    end
end


@testset "Masked rank CGNR" begin
    reg = HighOrderMRI.L2Regularization(0.05f0)
    params = Dict{Symbol,Any}(:reg=>reg, :iterations=>3)
    eligible = HighOrderMRI.use_masked_rank_cgnr
    @test eligible(params, 3)
    @test !eligible(params, 2)  # CGNR caps the iteration count at the number of columns.
    @test !eligible(merge(params, Dict(:x0 => zeros(ComplexF32, 10))), 10)  # Only scalar zero permits a masked solve.
    @test !eligible(merge(params, Dict(:x0=>1)), 10)
    @test !eligible(merge(params, Dict(:x0=>ones(ComplexF32, 10))), 10)
    @test !eligible(merge(params, Dict(:reg=>[reg])), 10)
    @test !eligible(merge(params, Dict(:reg=>HighOrderMRI.L2Regularization(ones(10)))), 10)

    if test_enabled("PRUNED_NORMAL")
        previous = AbstractNFFTs.active_backend()
        gpus = test_gpus("0,1,2")
        options = (; fft=:vkfft_pruned, schedule=:coil_rank_compact,
            native_ptx=ENV["HIGHORDERMRI_NATIVE_PTX"], vkfft_library=ENV["HIGHORDERMRI_VKFFT_LIBRARY"])
        rng = Random.Xoshiro(881)
        dims = (17, 16, 15)
        nt, nc, nr = 97, 7, 6
        mask = trues(prod(dims))
        mask[1:7:end] .= false
        idx = Int32.(findall(mask))
        nv = length(idx)
        q = randn(rng, ComplexF32, nt, nr) ./ sqrt(Float32(nv))
        basis = HighOrderMRI._packed_spatial_pack(randn(rng, ComplexF32, nv, nr))
        csm = randn(rng, ComplexF32, nv, nc)
        nodes = rand(rng, Float32, 3, nt, 1) .- 0.5f0
        data = randn(rng, ComplexF32, nt, nc)
        w = randn(rng, ComplexF32, nt)
        w[1:5:end] .= 0
        params[:reconSize] = dims
        params[:solver] = HighOrderMRI.CGNR
        op = HighOrderMRI.rank_shared_operator(q, basis, csm, idx, nodes, dims, nr;
            gpus, sample_batch_size=nt, options)
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            full = normalOperator(op, abs2.(w))
            restricted = HighOrderMRI.masked_rank_normal(op, abs2.(w))
            @test size(full) == size(normalOperator(op, abs2.(w))) == (prod(dims), prod(dims))
            @test size(restricted) == (nv, nv)
            @test size(op) == (nt*nc, prod(dims))
            x = randn(rng, ComplexF32, prod(dims))
            xm = CuArray(x[idx])
            @test Array(restricted*xm) ≈ Array(full*CuArray(x))[idx] rtol=1f-5
            rhs = HighOrderMRI.masked_rank_rhs(op, vec(data))
            @test length(rhs) == nv
            lifted = HighOrderMRI.expand_rank_image(op, rhs)
            @test all(iszero, lifted[.!mask])
            @test lifted ≈ Array(op'*CuArray(vec(data .* abs2.(w)))) rtol=1f-5

            nonzero = merge(params, Dict(:x0=>x, :iterations=>0))
            @test_throws ArgumentError recon_HOOp(op, data, w, nonzero; release_backend=false)
            image = recon_HOOp(op, data, w, params; release_backend=false)
            @test size(image) == dims
            @test all(iszero, vec(image)[.!mask])
            # A one-element regularizer list takes the full-grid path with identical λ.
            reference = recon_HOOp(op, data, w, merge(params, Dict(:reg=>[reg])))
            @test image ≈ reference rtol=1f-5
            @test op.normal_backend.operator === nothing
            @test_throws ErrorException restricted*xm

            # With f nonzero, (w*f, data/f) gives the same weighted system.
            f = fill(ComplexF32(0, 0.5), nt)
            f[2:2:end] .= 1
            expected = recon_HOOp(op, data ./ f, w .* f, params)
            actual = recon_HOOp(op, data, w, params; encoding_weights=f)
            @test actual ≈ expected rtol=1f-5
            full_params = merge(params, Dict(:reg=>[reg]))
            gpu = recon_HOOp(op, CuArray(data), CuArray(w), full_params; encoding_weights=CuArray(f))
            @test gpu ≈ expected rtol=1f-5
        finally
            close(op)
            AbstractNFFTs.set_active_backend!(previous)
            CUDA.device!(first(gpus))
        end
    end
end


@testset "W-CUR rank preparation" begin
    H = HighOrderMRI
    dims = (17, 16, 15)
    ns, nd, nc = 151, 3, 5
    mask = trues(dims)
    mask[1:13:end] .= false
    idx = Int32.(findall(vec(mask)))
    nodes = zeros(Float32, 3, ns, nd)
    if test_enabled("PRUNED_NORMAL")
        previous = AbstractNFFTs.active_backend()
        gpus = test_gpus("0,1,2")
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
