@testset "Masked rank CGNR" begin
    reg = HighOrderMRI.L2Regularization(0.05f0)
    params = Dict{Symbol,Any}(:reg=>reg, :iterations=>3)
    eligible = HighOrderMRI.use_masked_rank_cgnr
    @test eligible(params, 3)
    @test !eligible(params, 2)  # CGNR caps the iteration count at the number of columns.
    @test !eligible(merge(params, Dict(:x0=>1)), 10)
    @test !eligible(merge(params, Dict(:x0=>ones(ComplexF32, 10))), 10)
    @test !eligible(merge(params, Dict(:reg=>[reg])), 10)
    @test !eligible(merge(params, Dict(:reg=>HighOrderMRI.L2Regularization(ones(10)))), 10)

    if get(ENV, "HIGHORDERMRI_TEST_PRUNED_NORMAL", "false") == "true"
        @eval import NonuniformFFTs
        previous = AbstractNFFTs.active_backend()
        gpus = parse.(Int, split(get(ENV, "HIGHORDERMRI_TEST_GPUS", "0,1,2"), ','))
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
        finally
            close(op)
            AbstractNFFTs.set_active_backend!(previous)
            CUDA.device!(first(gpus))
        end
    end
end
