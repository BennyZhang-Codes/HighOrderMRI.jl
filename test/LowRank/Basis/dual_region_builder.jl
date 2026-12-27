@testset "Dual-region tier and resource orchestration" begin
    tiers = HighOrderMRI._dual_region_tiers(; max_extra_tiers=1)
    @test [tier.cap for tier in tiers] == [64, 128, 208, 320, 480]
    @test all(tier.frozen for tier in tiers[1:4])
    @test !last(tiers).frozen
    @test length(HighOrderMRI._dual_region_tiers(; max_extra_tiers=0)) == 4
    @test all(tier.cap <= 17 for tier in HighOrderMRI._dual_region_tiers(; rank_max=17))
    @test_throws ArgumentError HighOrderMRI._dual_region_tiers(; rank_max=0)
    @test_throws ArgumentError HighOrderMRI._dual_region_tiers(; max_extra_tiers=-1)

    rng = Random.Xoshiro(73103)
    A = 0.01 .* randn(rng, 96, 2)
    P = 0.25 .* randn(rng, 80, 2)
    roi = collect(1:24)
    offsets = [1, 49, 97]
    storage = HighOrderMRI._dual_region_memory_estimate(A, P, first(tiers),
        (rows=48, rotation_voxels=48, probes=48, panel_rows=6, panel_voxels=7);
        chunk_size=23, spatial_bytes_per_entry=6, spatial_scale_block=32,
        deployment_rank=7)
    @test storage.q_bytes == 8*96*7
    @test storage.spatial_bytes == 6*80*7+4*7*cld(80, 32)
    result = HighOrderMRI._dual_region_build(A, P, roi, offsets;
        epsilon_H=1e-3, max_extra_tiers=0, chunk_size=23, retain_indices=true)
    @test result.construction_status === :computed
    @test result.empirical_status === :passed
    @test result.external_audit_status === :passed
    @test result.failure_reason === :none
    @test result.mask_error < 1e-3 && result.roi_error < 1e-3
    @test result.independence.rows && result.independence.voxels
    @test isdisjoint(result.independence.training_rows, result.independence.audit_rows)
    @test isdisjoint(result.independence.training_voxels, result.independence.audit_voxels)
    @test eltype(result.q) === eltype(result.S) === ComplexF32
    @test size(result.q) == (96, result.rank)
    @test size(result.S) == (80, result.rank)
    exact = HighOrderMRI._dual_region_phase(A, P)
    @test norm(ComplexF64.(result.q)*ComplexF64.(result.S)' - exact)/norm(exact) < 1e-3

    no_memory = HighOrderMRI._dual_region_build(A, P, roi, offsets;
        epsilon_H=1e-3, max_memory_bytes=1, chunk_size=23)
    @test no_memory.construction_status !== :computed
    @test no_memory.failure_reason === :memory_budget
    @test no_memory.q === nothing && no_memory.S === nothing
    @test no_memory.external_audit_status === :not_evaluated
    @test only(no_memory.attempts).action === :memory_budget
    @test only(no_memory.attempts).stage === :physical_geometry
    @test !haskey(no_memory.stages, :physical_geometry)

    times = reshape(A[:, 1], 48, 2)
    fieldmap = P[:, 1]
    bf = P[:, 2:2]
    coefficients = reshape(A[:, 2], 1, 48, 2)
    @test_throws ArgumentError HighOrderMRI.joint_dual_region_spatial_basis(
        times, fieldmap, bf, coefficients; epsilon_H=1e-3)
    pretransfer = HighOrderMRI.joint_dual_region_spatial_basis(
        times, fieldmap, bf, coefficients; epsilon_H=1e-3,
        roi_indices=roi, max_memory_bytes=1)
    @test pretransfer.failure_reason === :memory_budget
    @test only(pretransfer.attempts).stage === :phase_features

    no_time = HighOrderMRI._dual_region_build(A, P, roi, offsets;
        epsilon_H=1e-3, max_seconds=eps(Float64), chunk_size=23)
    @test no_time.construction_status !== :computed
    @test no_time.failure_reason === :time_budget
    @test no_time.q === nothing && no_time.external_audit_status === :not_evaluated

    # With a strict rank-one ceiling a varying phase cannot meet this target.
    # The final extra tier is still attempted, without silently raising the cap
    # or allocating/deploying S before the last screen.
    deployments = Ref(0)
    function counted_spatial(P, Acal, co; kwargs...)
        deployments[] += 1
        return HighOrderMRI._dual_region_dense_spatial(P, Acal, co; kwargs...)
    end
    capped = HighOrderMRI._dual_region_build(A, P, roi, offsets;
        epsilon_H=1e-7, rank_max=1, max_extra_tiers=1, chunk_size=23,
        deploy_spatial=counted_spatial)
    @test capped.construction_status !== :computed
    @test capped.rank == 1
    @test length(capped.attempts) == 5
    @test !last(capped.attempts).budgets.frozen
    @test all(attempt.budgets.cap == 1 for attempt in capped.attempts)
    @test deployments[] == 1
    @test capped.external_audit_status === :not_evaluated

    # Corrupt only sealed voxels in the actual deployed factor. Development
    # still passes, while the independent audit must fail without a retry.
    design = HighOrderMRI._dual_region_split(80, roi, offsets)
    sealed = union(design.audit_bg, design.audit_roi, design.audit2_bg, design.audit2_roi)
    deployments[] = 0
    function corrupted_spatial(P, Acal, co; kwargs...)
        deployments[] += 1
        deployed = HighOrderMRI._dual_region_dense_spatial(P, Acal, co; kwargs...)
        deployed.S[sealed, :] .*= 1.1f0
        return deployed
    end
    corrupted = HighOrderMRI._dual_region_build(A, P, roi, offsets;
        epsilon_H=1e-3, max_extra_tiers=1, chunk_size=23,
        deploy_spatial=corrupted_spatial)
    @test corrupted.development_pass
    @test corrupted.construction_status === :independent_audit_failed
    @test corrupted.external_audit_status === :failed
    @test corrupted.failure_reason === :independent_audit_failed
    @test corrupted.mask_error > 1e-3 || corrupted.roi_error > 1e-3
    @test deployments[] == 1
end

# A continuous Fourier panel whose accepted rank exceeds the fourth tier.
# This exercises real expansion on one GPU (about one minute on an RTX 3090).
if CUDA.functional() && test_enabled("DUAL_REGION_EXTENSION")
    @testset "Dual-region expansion past the frozen schedule" begin
        readout_length = 321
        A = reshape(collect(range(0.0, 1.0; length=8readout_length)), :, 1)
        P = reshape(collect(range(0.0, 325.0; length=12readout_length)), :, 1)
        roi = collect(5:24:size(P, 1))
        offsets = collect(1:readout_length:size(A, 1)+1)
        result = HighOrderMRI._dual_region_build(CuArray(A), CuArray(P), roi, offsets;
            epsilon_H=0.008, chunk_size=512)
        @test result.construction_status === :computed
        @test result.selected_tier == 5
        @test 320 < result.rank <= 480
        @test max(result.mask_error, result.roi_error) < 0.008
    end
end

@testset "Spatial projection budget is reported before independent audit" begin
    rng = Random.Xoshiro(37)
    A, P = rand(rng, 96, 2) .* 0.01, rand(rng, 80, 2)
    refuse(args...; kwargs...) = throw(HighOrderMRI.ProjectionBudgetError("projection exceeds the worker budget"))
    result = HighOrderMRI._dual_region_build(A, P, collect(1:24), [1,49,97];
        epsilon_H=0.05, deploy_spatial=refuse, managed_projection=true)
    @test result.failure_reason === :memory_budget
    @test result.S === nothing && result.q === nothing
    @test result.external_audit_status === :not_evaluated
    @test count(a -> get(a, :stage, nothing) === :spatial_projection, result.attempts) == 1
end

if CUDA.functional()
    @testset "Chunked temporal factor on CUDA" begin
        rng = Xoshiro(9714)
        for T in (Float32, Float64)
            A, P = CuArray(randn(rng, T, 23, 4)), CuArray(randn(rng, T, 13, 4))
            J = [9, 4, 11, 6, 2]
            L = CuArray(randn(rng, ComplexF64, length(J), 3))
            for U in (Int[], [7, 3])
                rotation = CuArray(randn(rng, ComplexF64, size(L, 2) + length(U), 3))
                candidate = (; Jidx=J, L, U, rotation, rank=2)
                for chunk_size in (7, 32)
                    q = HighOrderMRI._dual_region_full_q(A, P, candidate; chunk_size)
                    @test q isa Matrix{ComplexF32}
                    expected = mapreduce(vcat, 1:chunk_size:size(A, 1)) do lo
                        rows = lo:min(lo + chunk_size - 1, size(A, 1))
                        Array(HighOrderMRI._dual_region_evaluate(A, P, candidate, rows, candidate.rank))
                    end
                    @test q ≈ expected rtol=2eps(Float32)
                end
            end
        end

        # These two parent columns agree only after rounding to ComplexF32.
        A = CUDA.zeros(Float64, 5, 1)
        P = CUDA.zeros(Float64, 1, 1)
        candidate = (; Jidx=[1], L=CuArray(ComplexF64[1 1+2.0^-25]), U=Int[],
            rotation=CuArray(reshape(ComplexF64[1, -1], 2, 1)), rank=1)
        @test all(iszero, HighOrderMRI._dual_region_full_q(A, P, candidate; chunk_size=2))
    end
end


function test_dual_region_operator(array_type)
    d = joint_operator_test_problem(8)
    settings = (; method=:direct_shared, strategy=:global, policy=:dual_region,
        fieldmap=d.fieldmap, csm=d.csm, mask=d.mask, epsilon_H=0.01, arrayType=array_type, gpus=[0])
    report = Ref{Any}()
    op = HighOrderLowRankOp(d.grid, d.kspha, d.times; settings..., joint_basis_report=report)
    try
        @test report[].construction_status === :computed
        @test max(report[].mask_error, report[].roi_error) < settings.epsilon_H
        @test report[].rank == size(op.basis, 2)
        predicted = Array(op * array_type(d.x))
        reference = d.exact * d.x[vec(d.mask)]
        @test norm(predicted - reference) / norm(reference) < 0.01
        y = randn(Random.Xoshiro(55), ComplexF32, size(op, 1))
        @test dot(predicted, y) ≈ dot(d.x, Array(op' * array_type(y))) rtol=1e-4
    finally
        close(op)
    end
    @test_throws ErrorException HighOrderLowRankOp(d.grid, d.kspha, d.times; settings...,
        epsilon_H=1e-10, shared_rank_max=1, joint_basis_report=report)
    @test report[].construction_status !== :computed
    @test_throws ArgumentError HighOrderLowRankOp(d.grid, d.kspha, d.times;
        policy=:dual_region)
    @test_throws ArgumentError HighOrderLowRankOp(d.grid, d.kspha, d.times; settings...,
        adaptive_options=(; selection_pairs=32))
end

@testset "Direct Shared Global dual-region operator" begin
    test_dual_region_operator(Array)
    if TEST_CUDA_NFFT
        previous = AbstractNFFTs.active_backend()
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            test_dual_region_operator(CuArray)
        finally
            AbstractNFFTs.set_active_backend!(previous)
        end
    end
end
