function joint_basis_test_problem(::Type{T}) where T
    rng = Random.Xoshiro(731)
    nSam, nVox, nDyn, nTerm = 67, 193, 3, 3
    times = T.(rand(rng, nSam, nDyn) .* 0.02)
    fieldmap = T.(randn(rng, nVox) .* 2)
    bf = T.(randn(rng, nVox, nTerm) .* 0.1)
    kspha = T.(randn(rng, nTerm, nSam, nDyn) .* 0.1)
    temporal = hcat(vec(Float64.(times)), permutedims(reshape(Float64.(kspha), nTerm, :)))
    spatial = hcat(Float64.(fieldmap), Float64.(bf))
    exact = cis.(2π .* (temporal * spatial'))
    return (; times, fieldmap, bf, kspha, exact)
end

function test_joint_factors(arrayType, ::Type{T}) where T
    data = joint_basis_test_problem(T)
    report_ref = Ref{Any}()
    original = deepcopy(data)
    q = basis = nothing
    try
        q, basis, report = HighOrderMRI.joint_spatial_basis(
            data.times, data.fieldmap, data.bf, data.kspha;
            arrayType, rank_max=32, tol=T(1e-2), snapshots=64,
            sample_count=64, chunk_size=23, seed=1234, roi_tol=T(1e-2), report_ref,
        )
        approximation = Array(q) * Array(basis)'
        @test q isa arrayType
        @test basis isa arrayType
        @test eltype(q) == eltype(basis) == Complex{T}
        @test size(q) == (201, report.rank)
        @test size(basis) == (193, report.rank)
        @test report_ref[] === report
        @test report.passed && report.stage === :audit
        @test report.numerical_rank >= report.rank
        @test report.snapshot_tail >= 0
        @test report.gram_fallback isa Bool
        @test maximum(report.validation_errors) <= report.selection_tolerance < report.tolerance
        @test maximum(report.audit_errors) <= 1e-2
        @test maximum(report.roi_errors) <= 1e-2
        @test norm(approximation - data.exact) / norm(data.exact) < 1e-2
        @test norm(Array(basis)' * Array(basis) - I) < 100eps(T) * report.rank
        @test isempty(intersect(report.fit_indices, report.validation_voxels))
        @test isempty(intersect(report.fit_indices, report.audit_voxels))
        @test isempty(intersect(report.snapshot_indices, vec(report.validation_rows)))
        @test isempty(intersect(vec(report.validation_rows), vec(report.audit_rows)))
        @test report.disjoint_times
        for d in 1:3
            rows = report.audit_rows[:, d]
            columns = report.audit_voxels
            exact_error = norm(approximation[rows, columns] - data.exact[rows, columns]) /
                sqrt(length(rows) * length(columns))
            @test report.audit_errors[d] ≈ exact_error rtol=1e-4 atol=10eps(T)
        end
        @test data == original

        # Compare the Gram products of the fitted and exact phase matrices.
        rng = Random.Xoshiro(937)
        x = randn(rng, ComplexF64, 193)
        forward = approximation * x
        @test norm(approximation' * forward - data.exact' * (data.exact * x)) /
            norm(data.exact' * (data.exact * x)) < 2e-2
    finally
        HighOrderMRI.joint_synchronize(arrayType)
        HighOrderMRI.joint_release!(q)
        HighOrderMRI.joint_release!(basis)
    end

    # A failed bounded search must return diagnostics, never partial factors.
    for repeat in 1:2
        @test_throws ErrorException HighOrderMRI.joint_spatial_basis(
            data.times, data.fieldmap, data.bf, data.kspha;
            arrayType, rank_max=1, tol=T(1e-5), snapshots=16,
            sample_count=16, chunk_size=7, report_ref,
        )
        @test !report_ref[].passed && report_ref[].stage === :rank_limit
    end

    # With this seed, sample 2 is used for development and sample 3 for audit.
    # Only the unseen audit row has a nonconstant phase: developing a rank-one
    # model succeeds, but returning its completed factors would be incorrect.
    @test_throws ErrorException HighOrderMRI.joint_spatial_basis(
        reshape(T[0, 0, 1, 0], 4, 1), collect(range(-one(T), one(T); length=193)),
        zeros(T, 193, 0), zeros(T, 0, 4, 1);
        arrayType, tol=T(1e-2), sample_count=32, chunk_size=7, seed=1234, report_ref,
    )
    @test report_ref[].stage === :audit && !report_ref[].passed
    @test maximum(report_ref[].validation_errors) < 1e-2
    @test maximum(report_ref[].audit_errors) > 1e-2

    # Constant phase has one direction, including repeated snapshot geometry
    # and the smallest supported spatial partition with no residual terms.
    q, basis, report = HighOrderMRI.joint_spatial_basis(
        zeros(T, 1, 1), zeros(T, 4), zeros(T, 4, 0), zeros(T, 0, 1, 1);
        arrayType, tol=T(1e-5), chunk_size=3,
    )
    try
        @test report.rank == report.snapshots == 1
        @test report.passed && !report.disjoint_times
        @test Array(q) * Array(basis)' ≈ ones(Complex{T}, 1, 4) atol=10eps(T)
    finally
        HighOrderMRI.joint_synchronize(arrayType)
        HighOrderMRI.joint_release!(q)
        HighOrderMRI.joint_release!(basis)
    end
end

function test_joint_snapshot_numerical_rank(arrayType, ::Type{T}) where T
    nVox, K = 257, 64
    indices = collect(1:K)
    weights = ones(Int, K)
    for (temporal, spatial, expected_rank) in (
        (zeros(T, K, 1), ones(T, nVox, 1), 1),
        (reshape(T.(range(0, 0.04; length=K)), :, 1),
            reshape(T.(range(-100, 100; length=nVox)), :, 1), nothing),
    )
        for _ in 1:2
            basis = nothing
            try
                basis, orthogonality, numerical_rank, snapshot_tail, fallback =
                    HighOrderMRI.joint_snapshot_basis(temporal, spatial, indices,
                        weights, K, 31, arrayType)
                @test size(basis, 1) == nVox
                @test size(basis, 2) == numerical_rank < K
                @test orthogonality <= 100eps(T) * numerical_rank
                @test 0 <= snapshot_tail < 1e-2
                @test fallback isa Bool
                if !isnothing(expected_rank)
                    @test numerical_rank == expected_rank
                end
                Z = cis.(-2π .* (Float64.(spatial) * transpose(Float64.(temporal))))
                S = ComplexF64.(Array(basis))
                @test norm(Z - S * (S \ Z)) / norm(Z) < 1e-3
            finally
                HighOrderMRI.joint_synchronize(arrayType)
                HighOrderMRI.joint_release!(basis)
            end
        end
    end
end

@testset "Joint shared spatial basis" begin
    @testset "CPU $T" for T in (Float32, Float64)
        test_joint_factors(Array, T)
        test_joint_snapshot_numerical_rank(Array, T)
    end

    @testset "Input validation" begin
        d = joint_basis_test_problem(Float32)
        f = HighOrderMRI.joint_spatial_basis
        @test_throws DimensionMismatch f(d.times, d.fieldmap, d.bf[1:end-1, :], d.kspha)
        @test_throws DimensionMismatch f(d.times, d.fieldmap, d.bf, d.kspha[:, 1:end-1, :])
        @test_throws ArgumentError f(d.times, d.fieldmap, d.bf, d.kspha; tol=Float32(NaN))
        @test_throws ArgumentError f(d.times, d.fieldmap, d.bf, d.kspha; roi_tol=-1f0)
        @test_throws ArgumentError f(d.times, d.fieldmap, d.bf, d.kspha; rank_max=0)
        @test_throws ArgumentError f(d.times, d.fieldmap, d.bf, d.kspha; chunk_size=0)
        d.fieldmap[1] = Inf32
        @test_throws ArgumentError f(d.times, d.fieldmap, d.bf, d.kspha)
    end

    @testset "Independent high-B0 gate" begin
        times = repeat(reshape(collect(range(0.0, 0.1; length=131)), :, 1), 1, 4)
        fieldmap = zeros(4097)
        bf = zeros(4097, 0)
        kspha = zeros(0, 131, 4)
        report_ref = Ref{Any}()
        seed = 8
        order = randperm(Random.Xoshiro(seed), length(fieldmap))
        available = order[length(fieldmap) ÷ 2 + 1:end]
        n_random = min(1024, length(available) ÷ 2)
        audit_order = randperm(Random.Xoshiro(seed + 1), length(available))
        # Keep the isolated outlier outside the fit and both random checks;
        # its exact index may change with Julia's seeded permutation.
        outliers = setdiff(available[n_random+1:end], available[audit_order[1:n_random]])
        outlier = first(outliers)
        fieldmap[outlier] = 100
        q, basis, report = @test_logs (:warn, r"high-B0 region") HighOrderMRI.joint_spatial_basis(
            times, fieldmap, bf, kspha; rank_max=1, tol=0.08,
            snapshots=16, sample_count=32, chunk_size=77, seed, report_ref,
        )
        @test outlier in report.validation_roi && outlier in report.audit_roi
        @test report.passed && maximum(report.roi_errors) > 0.08
        @test_throws ErrorException HighOrderMRI.joint_spatial_basis(
            times, fieldmap, bf, kspha; rank_max=1, tol=0.08, roi_tol=0.08,
            snapshots=16, sample_count=32, chunk_size=77, seed, report_ref,
        )
        @test !report_ref[].passed
    end

    if CUDA.functional()
        @testset "CUDA $T" for T in (Float32, Float64)
            test_joint_factors(CuArray, T)
            test_joint_snapshot_numerical_rank(CuArray, T)
        end
    end
end


function test_joint_operator(arrayType, nZ; gpus=[0], normal_distribution=:single, nCha=2)
    data = joint_operator_test_problem(nZ; nCha)
    report = Ref{Any}()
    op = HighOrderLowRankOp(data.grid, data.kspha, data.times;
        data.fieldmap, data.csm, data.mask, arrayType, gpus,
        method=:direct_shared, strategy=:per_readout, shared_basis_tol=1f-3,
        shared_rank_max=32, joint_snapshots=32, joint_samples=64,
        joint_roi_tol=1f-3, joint_basis_report=report,
        normal_distribution, rsvd_chunk=23,
    )
    try
        @test op isa HighOrderLowRankOp
        @test report[].passed
        @test size(op) == (57 * nCha, length(data.mask))
        @test size(op.basis, 2) == report[].rank
        x = arrayType(data.x)
        y = arrayType(randn(Random.Xoshiro(913), ComplexF32, size(op, 1)))
        forward = op * x
        backward = op' * y
        reference = data.exact * data.x[vec(data.mask)]
        @test norm(Array(forward) - reference) / norm(reference) < 2e-3
        back_reference = data.exact' * Array(y)
        @test norm(Array(backward)[vec(data.mask)] - back_reference) / norm(back_reference) < 2e-3
        @test all(iszero, Array(backward)[.!vec(data.mask)])
        lhs, rhs = dot(forward, y), dot(x, backward)
        @test abs(lhs - rhs) / max(abs(lhs), abs(rhs)) < 1e-4
        weights = arrayType(ComplexF32.(range(0.5f0, 1f0; length=57)))
        E = ∘(WeightingOp(ComplexF32; weights, rep=nCha), op)
        normal = normalOperator(E)
        reference_normal = E' * (E * x)
        for repeat in 1:2
            result = normal * x
            @test norm(result - reference_normal) / norm(reference_normal) < 1e-4
        end
        close(op)
        @test op.normal_backend.operator === nothing
    finally
        close(op)
    end
end

@testset "Joint operator integration" begin
    @testset "CPU nZ=$nZ" for nZ in (1, 8)
        test_joint_operator(Array, nZ)
    end
    d = joint_operator_test_problem(1)
    @test_throws ArgumentError HighOrderLowRankOp(d.grid, d.kspha, d.times;
        d.fieldmap, d.csm, d.mask, method=:direct_shared, strategy=:per_readout, global_basis_tol=1f-2)
    @test_throws ArgumentError HighOrderLowRankOp(d.grid, d.kspha, d.times;
        d.fieldmap, d.csm, d.mask, method=:direct_shared, strategy=:per_readout, rsvd_distribution=:voxel)

    if TEST_CUDA_NFFT
        previous_backend = AbstractNFFTs.active_backend()
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            @testset "CUDA nZ=$nZ" for nZ in (1, 8)
                test_joint_operator(CuArray, nZ; gpus=[Int(CUDA.deviceid(CUDA.device()))])
            end
        finally
            AbstractNFFTs.set_active_backend!(previous_backend)
        end
    end
end
