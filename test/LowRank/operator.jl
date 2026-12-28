@testset "HighOrderLowRankOp" begin
    grid, kspha, times, fieldmap, csm, mask, recon_terms =
        highorder_lowrank_test_data()
    nSam = size(kspha, 2)
    nDyn = size(kspha, 3)
    nCha = size(csm, 3)
    L_rank = 2

    # A transposed sample/readout layout has the right length, but wrong nodes.
    nominal = kspha[2:4, :, :]
    for nodes in (permutedims(nominal, (1, 3, 2)), nominal[:, 1:end-1, :], nominal[:, :, 1:1])
        @test_throws DimensionMismatch HighOrderLowRankOp(grid, kspha, times;
            fieldmap, csm, mask, recon_terms="101", L_rank, k_nominal=nodes)
    end

    op = HighOrderLowRankOp(
        grid,
        kspha,
        times;
        fieldmap,
        csm,
        mask,
        recon_terms,
        L_rank,
        rsvd_seed=0,
        rsvd_finalize=:gram,
    )

    @test op.normal_backend.distribution === :single
    nVox = sum(mask)
    nPoint = nSam * nDyn
    for invalid in (NaN, Inf, -Inf, 2.0 * floatmax(T))
        diagonal = ones(Float64, nPoint * nCha)
        diagonal[end] = invalid
        @test_throws ArgumentError normalOperator(op, diagonal)
        @test_throws ArgumentError HighOrderMRI.normal_weights2(op, diagonal)
        @test_throws ArgumentError HighOrderMRI.normal_weights2(op, diagonal[end-nPoint+1:end])
    end
    expected_shared_rank_max = min(128, nVox, L_rank * nDyn)
    shared_rank = size(op.basis, 2)

    @test op.nDyn == nDyn
    @test 0 < shared_rank <= expected_shared_rank_max
    @test size(op.basis) == (nVox, shared_rank)
    @test size(op.q) == (nPoint, shared_rank)
    @test size(op.csm) == (nVox, nCha)
    @test eltype(op.q) == Complex{T}
    @test eltype(op.basis) == Complex{T}
    @test all(isfinite, Array(op.q))
    @test all(isfinite, Array(op.basis))
    @test !hasproperty(op, :u)
    @test !hasproperty(op, :v_shared)
    @test size(op.nfft_traj, 3) == nDyn
    @test size(op.nfft_traj, 2) == nSam
    @test AbstractNFFTs.size_out(op.nfftplan) == (nPoint,)
    @test length(op.workspace.k_signal) == nPoint
    @test length(op.workspace.k_weighted) == nPoint
    @test size(op) == (nSam * nCha * nDyn, prod(grid.matrixSize))
    @test op.normal_backend.distribution == :single
    @test op.normal_backend.operator === nothing

    x = Complex{T}.(reshape(T.(1:prod(grid.matrixSize)), :))
    y = op * x
    x_adj = adjoint(op) * y
    y_repeat = op * x
    @test y_repeat ≈ y rtol=T(1e-5) atol=T(1e-6)
    @test length(y) == nSam * nCha * nDyn
    @test length(x_adj) == prod(grid.matrixSize)

    y_scaled = similar(y)
    mul!(y_scaled, op, x, one(T), zero(T))
    @test y_scaled ≈ y rtol=T(1e-5) atol=T(1e-6)

    y_test = Complex{T}.(collect(1:length(y))) .* Complex{T}(T(0.1), T(-0.05))
    lhs = dot(op * x, y_test)
    rhs = dot(x, adjoint(op) * y_test)
    relerr = abs(lhs - rhs) / max(abs(lhs), abs(rhs), eps(T))
    @test relerr < T(1e-4)

    weights = Complex{T}.(range(T(0.5), T(1.0); length=nPoint))
    W = WeightingOp(Complex{T}; weights, rep=nCha)
    E = ∘(W, op)
    normal_op = normalOperator(E)
    @test !(normal_op isa HighOrderMRI.HighOrderLowRankNormalOp)
    @test normal_op * x ≈ adjoint(E) * (E * x) rtol=T(1e-4) atol=T(1e-5)

    squared_weights = abs2.(weights)
    repeated_squared_weights = repeat(squared_weights, nCha)
    W2 = WeightingOp(repeated_squared_weights)
    @test HighOrderMRI.normal_weights2(op, W2) ≈ real.(squared_weights)

    channel_dependent_weights = copy(repeated_squared_weights)
    channel_dependent_weights[end] *= T(2)
    @test_throws ArgumentError HighOrderMRI.normal_weights2(
        op,
        WeightingOp(channel_dependent_weights),
    )

    op_2d = HighOrderLowRankOp(
        grid,
        kspha[:, :, 1],
        times[:, 1];
        fieldmap,
        csm,
        mask,
        recon_terms,
        L_rank,
        rsvd_seed=0,
        rsvd_finalize=:gram,
    )
    shared_rank_2d = size(op_2d.basis, 2)
    @test op_2d.nDyn == 1
    @test size(op_2d.q) == (nSam, shared_rank_2d)
    @test size(op_2d.basis) == (sum(mask), shared_rank_2d)
    @test AbstractNFFTs.size_out(op_2d.nfftplan) == (nSam,)
    @test size(op_2d) == (nSam * nCha, prod(grid.matrixSize))
end

@testset "global shared-basis recompression" begin
    T = Float32
    # Scaling random columns leaves the spectral tail to chance. Prescribe
    # the singular values so the rank-two truncation has a known error.
    rng = Random.Xoshiro(2026)
    basis = Matrix(qr(randn(rng, Complex{T}, 11, 4)).Q)
    left = Matrix(qr(randn(rng, Complex{T}, 17, 4)).Q)
    rotation = Matrix(qr(randn(rng, Complex{T}, 4, 4)).Q)
    spectrum = T[1, 0.2, 0.03, 0.002]
    q = left * Diagonal(spectrum) * adjoint(rotation)
    reference = q * adjoint(basis)
    q_compressed, basis_compressed, stats =
        HighOrderMRI.global_recompress_shared_basis(q, basis, T(0.1))
    compressed = q_compressed * adjoint(basis_compressed)

    @test stats.rank == 2 < stats.pre_rank
    @test stats.relative_error ≈ norm(spectrum[3:4]) / norm(spectrum) rtol=T(2e-4)
    @test stats.relative_error <= T(0.1) + T(1e-5)
    @test norm(reference - compressed) / norm(reference) ≈ stats.relative_error rtol=T(2e-4)
    @test stats.basis_orthogonality_error < T(1e-4)

    grid, kspha, times, fieldmap, csm, mask, recon_terms = highorder_lowrank_test_data()
    common_kwargs = (; fieldmap, csm, mask, recon_terms, L_rank=2, rsvd_seed=0, rsvd_finalize=:gram)
    op_full = HighOrderLowRankOp(grid, kspha, times; common_kwargs...)
    op_global = HighOrderLowRankOp(grid, kspha, times; common_kwargs..., global_basis_tol=T(0.2))
    @test size(op_global.q, 2) <= size(op_full.q, 2)
    rng = Random.Xoshiro(2026)
    x = randn(rng, Complex{T}, prod(grid.matrixSize))
    y = randn(rng, Complex{T}, size(op_global, 1))
    lhs = dot(op_global * x, y)
    rhs = dot(x, adjoint(op_global) * y)
    @test abs(lhs - rhs) / max(abs(lhs), abs(rhs), eps(T)) < T(1e-4)
end


mutable struct RebuildHOOpTestResource
    closed :: Bool
end

Base.close(resource::RebuildHOOpTestResource) = (resource.closed = true)


@testset "@rebuild_HOOp lifecycle" begin
    resource = RebuildHOOpTestResource(false)
    old_resource = resource
    constructor_saw_nothing = Ref(false)

    result = @rebuild_HOOp resource begin
        constructor_saw_nothing[] = resource === nothing
        RebuildHOOpTestResource(false)
    end

    @test old_resource.closed
    @test constructor_saw_nothing[]
    @test result === resource
    @test !resource.closed

    failed_resource = RebuildHOOpTestResource(false)
    old_failed_resource = failed_resource
    @test_throws ErrorException @rebuild_HOOp failed_resource error("constructor failed")
    @test old_failed_resource.closed
    @test failed_resource === nothing

    nothing_resource = nothing
    @rebuild_HOOp nothing_resource RebuildHOOpTestResource(false)
    @test nothing_resource isa RebuildHOOpTestResource
end
