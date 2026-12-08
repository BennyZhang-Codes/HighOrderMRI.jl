using Test
using LinearAlgebra
using Random
using CUDA

@testset "Ascending masked voxel complement" begin
    for excluded in (Int[], [1], [12], [1, 2, 6, 7, 12], [9, 2, 9, 1, 6], 1:12)
        @test HighOrderMRI._dual_region_available_voxels(12, excluded) == setdiff(1:12, excluded)
    end
end

@testset "Dec4 prospective sampling matches frozen draws" begin
    # These ordinals come directly from the archived design.py (converted once
    # from zero-based to one-based labels), including a short skipped readout.
    roi = collect(1:12)
    offsets = [1, 23, 40, 48, 81]
    split = HighOrderMRI._dual_region_split(40, roi, offsets)
    @test split.dev_bg == [23, 39]
    @test split.dev2_bg == [32, 35]
    @test split.audit_bg == [19, 33]
    @test split.audit2_bg == [15, 24]
    @test split.dev_roi == [4]
    @test split.dev2_roi == [9]
    @test split.audit_roi == [5]
    @test split.audit2_roi == [12]
    @test split.dev_rows == [9, 14, 29, 57, 66, 70]
    @test split.dev2_rows == [3, 15, 31, 53, 60, 69]
    @test split.audit_rows == [7, 20, 28, 52, 62, 74]
    @test split.audit2_rows == [4, 18, 24, 55, 65, 77]
    weights = [10, 10, 15, 10, 10, 11] ./ 66
    prefixes = (:dev, :dev2, :audit, :audit2)
    all_rows = reduce(vcat, [getproperty(split, Symbol(prefix, :_rows)) for prefix in prefixes])
    @test length(unique(all_rows)) == length(all_rows)
    @test isempty(intersect(all_rows, vcat(offsets[1:end-1], offsets[2:end].-1)))
    @test isempty(intersect(all_rows, 40:47))
    for prefix in prefixes
        @test getproperty(split, Symbol(prefix, :_row_weights)) == weights
    end
    for stratum in (:bg, :roi)
        sites = reduce(vcat, [getproperty(split, Symbol(prefix, :_, stratum)) for prefix in prefixes])
        @test length(unique(sites)) == length(sites)
    end
    @test split == HighOrderMRI._dual_region_split(40, reverse(roi), offsets)
    @test_throws ArgumentError HighOrderMRI._dual_region_split(40, [1, 2, 2, 3, 4], offsets)
    @test_throws ArgumentError HighOrderMRI._dual_region_split(40, [1, 2, 3, 4], offsets)
    @test_throws ArgumentError HighOrderMRI._dual_region_split(16, collect(1:12), offsets)
    @test_throws ArgumentError HighOrderMRI._dual_region_split(40, roi, [0, 10])
    @test_throws ArgumentError HighOrderMRI._dual_region_split(40, roi, [1, 1, 11])
    @test_throws ArgumentError HighOrderMRI._dual_region_split(40, roi, [1, 10])
    # The frozen minimum population leaves one independent site per stratum.
    small = HighOrderMRI._dual_region_split(10, collect(1:5), [1, 11])
    @test length(small.dev_bg) == length(small.dev_roi) == 1
end

@testset "Dec4 time allocation and spatial strata match archived samples" begin
    # Frozen integer linspace retains FP64 floor behavior at interior ties.
    @test HighOrderMRI._dual_region_linspace_ids(2, 124, 15)[8] == 62
    offsets = [1, 23, 40, 48, 81]
    split = HighOrderMRI._dual_region_split(40, collect(1:12), offsets)
    blocked = sort!(reduce(vcat, [getproperty(split, Symbol(prefix, :_rows))
        for prefix in (:dev, :dev2, :audit, :audit2)]))
    arc = mod.(0:79, 9) .* .125
    arc[offsets[1:end-1]] .= 0
    expected = [1, 2, 8, 12, 17, 21, 22, 23, 26, 27, 33, 34, 35, 38, 39,
        40, 43, 44, 46, 47, 48, 49, 54, 56, 63, 71, 72, 73, 75, 79, 80]
    sampled = HighOrderMRI._dual_region_time_points(offsets, blocked, arc, 31, 132)
    @test sampled == expected
    @test isempty(intersect(sampled, blocked))
    @test issubset(vcat(offsets[1:end-1], offsets[2:end].-1), sampled)
    @test HighOrderMRI._dual_region_time_points(offsets, blocked, arc, 31, 132;
        endpoints=false) == [1, 8, 11, 16, 17, 22, 25, 27, 30, 32, 34, 35,
        36, 39, 41, 42, 45, 47, 48, 51, 54, 56, 61, 63, 64, 68, 71, 72, 75, 79, 80]
    @test HighOrderMRI._dual_region_time_points(offsets, blocked, arc, 1000, 132) == setdiff(1:80, blocked)
    @test_throws ArgumentError HighOrderMRI._dual_region_time_points(offsets, collect(1:80), arc, 31, 132)
    @test_throws ArgumentError HighOrderMRI._dual_region_time_points(offsets, [81], arc, 31, 132)
    @test_throws ArgumentError HighOrderMRI._dual_region_time_points(offsets, blocked, -ones(80), 31, 132)
    @test_throws ArgumentError HighOrderMRI._dual_region_time_points([1, 80], blocked, arc, 31, 132)
    @test HighOrderMRI._dual_region_allocate([7, 4, 2, 9], [.4, .2, .1, .3], [2, 2, 2, 2], 17) == [7, 3, 2, 5]
    selected = HighOrderMRI._dual_region_stratified(collect(1:2:19), collect(3:4:19), 3, 4,
        HighOrderMRI._dual_region_rng(3072124); score=Float64.(0:9))
    @test selected == (ids=[13, 9, 17, 11, 19, 3, 15], nb=3, nr=4)
    @test_throws ArgumentError HighOrderMRI._dual_region_stratified([1, 2], [1, 2], 3, 4,
        HighOrderMRI._dual_region_rng(1))
end

@testset "Dec4 phase geometry uses FP64 and excludes all validation panels" begin
    rng = MersenneTwister(1714)
    A = randn(rng, Float32, 120, 4) .* .4f0
    P = randn(rng, Float32, 80, 4) .* .3f0
    reference = [cis(2π * sum(Float64(A[t, j]) * Float64(P[v, j]) for j in axes(A, 2)))
        for t in axes(A, 1), v in axes(P, 1)]
    phase = HighOrderMRI._dual_region_phase(A, P)
    @test eltype(phase) == ComplexF64
    @test norm(phase-reference) / norm(reference) < 2e-15
    @test HighOrderMRI._dual_region_phase(-A, P) ≈ conj.(phase)
    @test_throws DimensionMismatch HighOrderMRI._dual_region_phase(A, P[:, 1:3])
    offsets = [1, 49, 82, 121]
    roi = collect(1:24)
    split = HighOrderMRI._dual_region_split(size(P, 1), roi, offsets)
    excluded_v = reduce(vcat, [getproperty(split, Symbol(prefix, :_, group))
        for prefix in (:dev, :dev2, :audit, :audit2) for group in (:bg, :roi)])
    excluded_t = reduce(vcat, [getproperty(split, Symbol(prefix, :_rows))
        for prefix in (:dev, :dev2, :audit, :audit2)])
    design = HighOrderMRI._dual_region_physical_design(A, P, roi, offsets, excluded_v, excluded_t)
    @test design.reservoir == setdiff(1:size(P, 1), excluded_v)
    @test length(design.landmarks) <= 192
    for selection in (design.probes, design.train, design.rot)
        @test length(unique(selection.ids)) == length(selection.ids) == selection.nb + selection.nr
        @test isempty(intersect(selection.ids, excluded_v))
        @test isempty(intersect(selection.ids[1:selection.nb], roi))
        @test issubset(selection.ids[selection.nb+1:end], roi)
    end
    @test isempty(intersect(design.pool, excluded_v))
    @test isempty(intersect(design.landmarks, excluded_t))
    @test isempty(intersect(design.candidates, excluded_t))
    @test length(design.candidates) == 120 - length(excluded_t)
    @test all(iszero, design.arc[offsets[1:end-1]])
    for t in setdiff(2:120, offsets[1:end-1])
        # Independent physical definition: RMS phase increment at probe sites.
        delta = Float64.(A[t, :]) - Float64.(A[t-1, :])
        expected_arc = sqrt(sum(abs2, Float64.(P[design.probes.ids, :]) * delta) / length(design.probes.ids))
        @test isapprox(design.arc[t], expected_arc; rtol=2e-14, atol=1e-15)
    end
    @test_throws ArgumentError HighOrderMRI._dual_region_physical_design(A, P, roi, offsets,
        collect(1:size(P, 1)), excluded_t)
    # The per-readout minimum can exceed 192; only the geometry sketch thins.
    short_offsets = collect(1:10:2001)
    short_A = randn(rng, Float32, 2000, 2) .* .2f0
    short_P = randn(rng, Float32, 20, 2) .* .3f0
    short = HighOrderMRI._dual_region_physical_design(short_A, short_P, collect(1:8),
        short_offsets, Int[], Int[])
    @test length(short.landmarks) == 192
    @test length(short.candidates) == 2000
    @test issubset(vcat(short_offsets[1:end-1], short_offsets[2:end].-1), short.candidates)
end

@testset "Dec4 QR selects physical candidates without replacement" begin
    A = sin.(reshape(1:240, 80, 3) .* .137) .* .8
    P = cos.(reshape(1:120, 40, 3) .* .113) .* .9
    probes = (ids=[15, 19, 23, 27, 29, 34, 37, 40, 1, 3, 6, 9], nb=8, nr=4)
    candidates = [1, 4, 7, 11, 14, 18, 22, 26, 31, 36, 42, 48, 53, 59, 64, 70, 75, 80]
    selected = HighOrderMRI._dual_region_adc_qr(A, P, probes, .3, candidates, 6)
    # Archived sampling.py + SciPy EVD/QR, using a resolved synthetic geometry.
    @test selected == [48, 70, 26, 64, 53, 14]
    @test length(unique(selected)) == 6
    @test issubset(selected, candidates)
    mapping = cis.((reshape(1:24, 6, 4).^2) .* .09)
    pool = [1, 3, 6, 9, 12, 15, 19, 23, 27, 29, 34, 37]
    voxels = HighOrderMRI._dual_region_voxel_qr(A, P, collect(1:12), selected, mapping, pool, 7)
    @test voxels == [27, 6, 37, 3, 19, 12, 34]
    @test length(unique(voxels)) == 7
    @test issubset(voxels, pool)
    @test_throws ArgumentError HighOrderMRI._dual_region_adc_qr(A, P, probes, .3, candidates, 19)
    @test_throws ArgumentError HighOrderMRI._dual_region_voxel_qr(A, P, collect(1:12), selected, mapping, pool, 13)
end

@testset "Dec4 sampling supports one CUDA device" begin
    if CUDA.functional()
        rng = MersenneTwister(1913)
        A = randn(rng, Float32, 80, 3) .* .4f0
        P = randn(rng, Float32, 40, 3) .* .3f0
        offsets = [1, 23, 40, 48, 81]
        roi = collect(1:12)
        split = HighOrderMRI._dual_region_split(40, roi, offsets)
        excluded_v = reduce(vcat, [getproperty(split, Symbol(prefix, :_, group))
            for prefix in (:dev, :dev2, :audit, :audit2) for group in (:bg, :roi)])
        excluded_t = reduce(vcat, [getproperty(split, Symbol(prefix, :_rows))
            for prefix in (:dev, :dev2, :audit, :audit2)])
        a, p = CuArray(A), CuArray(P)
        @test HighOrderMRI._dual_region_phase(a, p) isa CuArray{ComplexF64}
        @test Array(HighOrderMRI._dual_region_phase(a, p)) ≈ HighOrderMRI._dual_region_phase(A, P)
        cpu = HighOrderMRI._dual_region_physical_design(A, P, roi, offsets, excluded_v, excluded_t)
        gpu = HighOrderMRI._dual_region_physical_design(a, p, roi, offsets, excluded_v, excluded_t)
        @test gpu.reservoir == cpu.reservoir
        @test gpu.landmarks == cpu.landmarks
        @test gpu.probes == cpu.probes
        @test gpu.arc ≈ cpu.arc
        adc = HighOrderMRI._dual_region_adc_qr(a, p, gpu.probes, .3, gpu.candidates, 4)
        @test length(unique(adc)) == 4
        @test issubset(adc, gpu.candidates)
        mapping = CuArray(randn(rng, ComplexF64, 4, 3))
        voxels = HighOrderMRI._dual_region_voxel_qr(a, p, roi, adc, mapping, gpu.pool, 5)
        @test length(unique(voxels)) == 5
        @test issubset(voxels, gpu.pool)
    else
        @test_skip "CUDA is unavailable"
    end
end
