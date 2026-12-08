using Test, Random, LinearAlgebra

@testset "Weighted CUR deployed factors and budget failures" begin
    rng = Random.Xoshiro(7935)
    A = 0.044f0 .* randn(rng, Float32, 121, 2)
    P = 0.25f0 .* randn(rng, Float32, 113, 2)
    roi = HighOrderMRI._weighted_cur_roi(view(P, :, 1), 0.2)
    options = (; epsilon_H=0.008, rank_max=8, time_samples=48, space_samples=38,
        retain_indices=true, chunk_size=45, seed=817)
    dense = HighOrderMRI._weighted_cur_build(A, P, roi, [1, 122]; options...)
    @test dense.construction_status === :computed
    @test dense.policy === :weighted_cur
    @test dense.development_pass && dense.independent_audit_pass
    @test dense.certification_status === :not_requested
    @test dense.audit_scope === :reserved_time_and_spatial_bulk_with_operational_local_diagnostics
    @test dense.rank > 1
    @test last(dense.attempts).rank == dense.rank
    @test length(dense.attempts) == dense.rank
    @test all(x -> !x.passed, dense.attempts[1:end-1])
    @test max(dense.mask_error, dense.roi_error) <= options.epsilon_H
    @test dense.independence.rows && dense.independence.voxels
    @test dense.local_errors.endpoints.time_samples == 2
    @test dense.local_errors.tail.time_samples == 1
    @test dense.calibration_rounding_rtol == 8eps(Float32)
    @test dense.calibration_rounding_difference <= dense.calibration_rounding_rtol

    packed = HighOrderMRI._weighted_cur_build(A, P, roi, [1, 122]; options...,
        fixed_rank=dense.rank, spatial_storage=:packed24)
    @test packed.construction_status === :computed
    @test packed.selected_indices.t == dense.selected_indices.t
    @test packed.selected_indices.j == dense.selected_indices.j
    @test packed.q == dense.q
    @test packed.S isa HighOrderMRI.PackedSpatialBasis
    @test size(packed.S) == (size(P, 1), dense.rank)
    @test size(packed.S.scales, 1) == cld(size(P, 1), 32)
    @test norm(Matrix(packed.S)-dense.S) / norm(dense.S) < 4e-7

    equal = HighOrderMRI._weighted_cur_build(A, P, roi, [1, 122]; options...,
        fixed_rank=dense.rank, spatial_storage=:packed24, roi_weight=0.0)
    weighted_indices, equal_indices = packed.selected_indices, equal.selected_indices
    @test equal.rank == packed.rank
    @test equal.independent_audit_pass
    @test all(key -> getproperty(equal_indices, key) == getproperty(weighted_indices, key),
        (:t, :j, :wt, :development, :audit))
    @test sum(weighted_indices.wv) ≈ 1.25
    @test sum(equal_indices.wv) ≈ 1.0
    @test sum(equal_indices.wv[in.(equal_indices.j, Ref(Set(roi)))]) ≈ length(roi)/size(P, 1)

    budget = HighOrderMRI._weighted_cur_build(A, P, roi, [1, 122]; options...,
        max_memory_bytes=8)
    @test budget.failure_reason === :memory_budget
    @test budget.q === nothing && budget.S === nothing
    timeout = HighOrderMRI._weighted_cur_build(A, P, roi, [1, 122]; options...,
        max_seconds=eps())
    @test timeout.failure_reason === :time_budget
    @test timeout.q === nothing && timeout.S === nothing
    unavailable = HighOrderMRI._weighted_cur_build(zeros(Float32, size(A)), P, roi,
        [1, 122]; options..., fixed_rank=2)
    @test unavailable.failure_reason === :rank_unavailable
    @test unavailable.resolved_rank == 1
end

@testset "Weighted CUR freezes rank before the independent audit" begin
    A = zeros(Float32, 16, 1)
    A[6:7] .= 0.36f0
    P = reshape(collect(range(0f0, 1f0; length=20)), :, 1)
    samples = (; t=[1, 4, 11], j=[1, 20], wt=[0.2, 0.3, 0.5], wv=[0.8, 0.45])
    panels = (
        development=(; rows=[2,3], voxels=[2,18], nb=1, weights=[0.5,0.5]),
        audit=(; rows=[6,7], voxels=[3,19], nb=1, weights=[0.5,0.5]),
    )
    for wv in (samples.wv, [0.8, 0.2])
        result = HighOrderMRI._weighted_cur_build(A, P, 17:20, [1, 9, 17];
            epsilon_H=1e-3, rank_max=3, samples=(; samples..., wv), panels,
            spatial_storage=:packed24, retain_indices=true)
        @test result.development_pass
        @test !result.independent_audit_pass
        @test result.empirical_status === :failed
        @test result.failure_reason === :independent_tolerance
        @test result.rank == only(result.attempts).rank == 1
        @test result.q === nothing && result.S === nothing
        @test result.local_errors == (; endpoints=nothing, tail=nothing)
    end
end
