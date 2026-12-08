using Test
using LinearAlgebra
using Random: Xoshiro
using CUDA
using HighOrderMRI

function dual_region_fit_problem(array_type=Array)
    t = collect(range(-1.0, 1.0; length=96))
    v = collect(range(-1.0, 1.0; length=84))
    A = hcat(0.8 .* t, 0.31 .* sin.(3.1 .* t), 0.19 .* cos.(2.3 .* t))
    P = hcat(v, 0.7 .* v .^ 2, sin.(2.4 .* v))
    roi = collect(57:84)
    train = (; ids=vcat(collect(1:2:55), collect(57:2:83)), nb=28, nr=14)
    rot = (; ids=vcat(collect(2:2:56), collect(58:2:84)), nb=28, nr=14)
    return (; A=array_type(A), P=array_type(P), roi, train, rot, mass=1 / 3)
end

function dual_region_reference_error(residual, weights, nb, mass)
    background = sum(weights .* vec(sum(abs2, residual[:, 1:nb]; dims=2))) / nb
    region = sum(weights .* vec(sum(abs2, residual[:, nb+1:end]; dims=2))) /
        (size(residual, 2) - nb)
    return [sqrt((1 - mass) * background + mass * region), sqrt(region)]
end

function test_dual_region_fit_backend(array_type)
    d = dual_region_fit_problem(array_type)
    f = HighOrderMRI
    anchors, rows = collect(1:6:96), collect(1:80)
    J, L, detail = f._dual_region_parent(d.A, d.P, d.roi, anchors, rows,
        d.train, collect(1:84), 18, 8)
    @test length(J) == 18
    @test length(unique(J)) == 18
    @test size(L) == (18, detail.parent_rank)
    @test 1 <= detail.parent_rank <= 8
    @test detail.temporal_resolved >= detail.parent_rank
    @test detail.spatial_resolved >= detail.parent_rank
    @test all(isfinite, Array(L))

    # Build the two physical subspaces independently by SVD, then compare the
    # fitted parent span with the dominant two-sided projected physical target.
    exact_rows = cis.(2π .* (Array(d.A[rows, :]) * transpose(Array(d.P))))
    root_weights = sqrt.(vcat(fill((1 - d.mass) / d.train.nb, d.train.nb),
        fill((d.mass + 0.25) / d.train.nr, d.train.nr)))
    spatial_dictionary = cis.(-2π .* (Array(d.P[d.train.ids, :]) *
        transpose(Array(d.A[anchors, :])))) .* root_weights
    spatial_svd = svd(spatial_dictionary)
    spatial_keep = spatial_svd.S .> first(spatial_svd.S) * 1e-5
    temporal_svd = svd(exact_rows[:, J] ./ sqrt(length(rows)))
    temporal_keep = temporal_svd.S .> first(temporal_svd.S) * 1e-5
    temporal_span = temporal_svd.U[:, temporal_keep]
    physical_core = temporal_span' * (exact_rows[:, d.train.ids] .* transpose(root_weights)) *
        spatial_svd.U[:, spatial_keep]
    reference_span = temporal_span * svd(physical_core).U[:, 1:detail.parent_rank]
    actual_span = Matrix(qr(exact_rows[:, J] * Array(L)).Q)
    @test norm(actual_span * actual_span' - reference_span * reference_span') < 5e-4

    U = f._dual_region_extra_voxels(d.A, d.P, J, L, rows, d.rot, 4)
    @test 0 < length(U) <= 4
    @test length(unique(U)) == length(U)
    @test all(in(d.rot.ids), U)
    @test isempty(f._dual_region_extra_voxels(d.A, d.P, J, L, rows, d.rot, 0))
    dictionary = f._dual_region_dictionary(d.A, d.P, J, L, U, rows)
    exact = cis.(2π .* (Array(d.A[rows, :]) * transpose(Array(d.P))))
    rounded_parent = ComplexF64.(ComplexF32.(exact[:, J] * Array(L)))
    @test Array(dictionary[:, 1:size(L, 2)]) == rounded_parent
    @test Array(dictionary[:, size(L, 2)+1:end]) ≈ exact[:, U] rtol=2e-14

    rotation = f._dual_region_rotation(d.A, d.P, J, L, U, rows, d.rot, 8, d.mass)
    learned = Array(dictionary * rotation)
    @test norm(learned' * learned - I) < 1e-5
    target = exact[:, d.rot.ids]
    weights = vcat(fill((1 - d.mass) / d.rot.nb, d.rot.nb),
        fill((d.mass + 0.25) / d.rot.nr, d.rot.nr))
    projected = (learned' * target) .* transpose(sqrt.(weights))
    energy = projected * projected'
    @test norm(energy - Diagonal(diag(energy))) / norm(energy) < 1e-6
    @test all(diff(real.(diag(energy))) .<= 1e-9)

    # A fixed, rounded deployed basis must be calibrated with its own values.
    q = ComplexF32.(dictionary * rotation)
    coefficient_map = f._dual_region_coefficient_map(q)
    reference_map = pinv(ComplexF64.(Array(q)); rtol=1e-10)'
    @test Array(coefficient_map) ≈ reference_map rtol=2e-5
    @test q isa (array_type === Array ? Matrix : CuMatrix)
end

function test_dual_region_screen_backend(array_type)
    f = HighOrderMRI
    d = dual_region_fit_problem(array_type)
    calibration = collect(1:2:95)
    panels = [
        (; rows=collect(2:4:94), voxels=vcat(collect(2:3:56), collect(58:3:84)),
            nb=19, weights=array_type(fill(1 / 24, 24))),
        (; rows=collect(4:4:92), voxels=vcat(collect(1:4:55), collect(57:3:84)),
            nb=14, weights=array_type(collect(1:23) ./ sum(1:23))),
    ]
    # Exact physical columns create a nested time basis without reusing the
    # production dictionary or coefficient map in the independent reference.
    all_truth = cis.(2π .* (Array(d.A) * transpose(Array(d.P))))
    q = ComplexF64.(ComplexF32.(all_truth[:, [1, 84, 31, 66, 15, 49, 73, 42]]))
    for deficient in (false, true)
        basis = copy(q)
        if deficient
            basis[:, 3] = basis[:, 2]
            basis[:, 6] .= 0
        end
        qc = array_type(basis[calibration, :])
        qval = [array_type(basis[panel.rows, :]) for panel in panels]
        choice, records, ideal = f._dual_region_screen(d.A, d.P, qc, qval,
            calibration, panels, d.mass, 1e-15, 8)
        @test ideal !== nothing
        @test Set(record.rank for record in records) == Set((1, 4, 8))
        @test choice.worst == minimum(record.worst for record in records)
        reference = map(1:8) do rank
            fit = pinv(basis[calibration, 1:rank]; rtol=1e-10)
            map(panels) do panel
                coefficients = fit * all_truth[calibration, panel.voxels]
                residual = basis[panel.rows, 1:rank] * coefficients -
                    all_truth[panel.rows, panel.voxels]
                dual_region_reference_error(residual, Array(panel.weights), panel.nb, d.mass)
            end
        end
        # Ranks five and six fail before seven passes. Reusing a refinement
        # buffer must preserve the scores for every intervening rank.
        worst = [maximum(maximum, scores) for scores in reference]
        threshold = (worst[6] + worst[7]) / 2
        refined, refinement, refined_ideal = f._dual_region_screen(d.A, d.P, qc, qval,
            calibration, panels, d.mass, threshold / 0.82, 8)
        @test refined.rank == 7
        @test refined.worst ≈ worst[7] rtol=2e-5
        @test [record.rank for record in refinement] == [1, 4, 5, 6, 7, 8]
        @test refined_ideal === nothing
        for record in Iterators.flatten((records, refinement))
            @test reduce(vcat, record.errors) ≈ reduce(vcat, reference[record.rank]) rtol=2e-5 atol=2e-10
        end
        for (panel, score) in zip(panels, ideal)
            root_weights = sqrt.(Array(panel.weights))
            weighted_basis = basis[panel.rows, :] .* root_weights
            weighted_truth = all_truth[panel.rows, panel.voxels] .* root_weights
            residual = (weighted_basis * pinv(weighted_basis; rtol=1e-10) * weighted_truth -
                weighted_truth) ./ root_weights
            expected = dual_region_reference_error(residual, Array(panel.weights), panel.nb, d.mass)
            @test score ≈ expected rtol=2e-5 atol=2e-10
        end
    end
end

@testset "Dual-region physical fit" begin
    @testset "CPU" begin
        test_dual_region_fit_backend(Array)
        test_dual_region_screen_backend(Array)
    end
    @testset "Coefficient-map cutoff" begin
        # A weak last column must not corrupt an otherwise resolved prefix.
        q = ComplexF64[1 0 0; 0 1 0; 0 0 1e-12; 0 0 0]
        @test HighOrderMRI._dual_region_coefficient_map(q) ≈ ComplexF64[1 0 0; 0 1 0; 0 0 0; 0 0 0]
        @test HighOrderMRI._dual_region_coefficient_map(q[:, 1:2])' * q[:, 1:2] ≈ I
        @test iszero(HighOrderMRI._dual_region_coefficient_map(zeros(ComplexF64, 4, 2)))
    end
    @testset "Nonmonotone prefixes and calibration diagnostics" begin
        A, P = zeros(6, 1), zeros(4, 1)
        panel = (; rows=[5, 6], voxels=collect(1:4), nb=2, weights=[0.5, 0.5])
        qc = Matrix{ComplexF64}(I, 4, 4)
        qval = [ComplexF64[0 1 -2 2; 0 1 -2 2]]
        choice, records, ideal = HighOrderMRI._dual_region_screen(A, P, qc, qval,
            collect(1:4), [panel], 0.5, 0.1, 4)
        @test choice.rank == 2
        @test [record.rank for record in records] == [1, 2, 4]
        @test choice.worst < 1e-14
        @test ideal === nothing

        # The best calibration prediction equals two, while the development time
        # subspace contains the exact constant truth. The ideal fit must remain
        # a diagnostic and cannot cause this calibration to pass.
        choice, _, ideal = HighOrderMRI._dual_region_screen(A, P, qc,
            [fill(2.0 + 0im, 2, 4)], collect(1:4), [panel], 0.5, 0.1, 4)
        @test choice.worst ≈ 1.0
        @test maximum(only(ideal)) < 1e-14
    end
    if CUDA.functional()
        @testset "CUDA" begin
            test_dual_region_fit_backend(CuArray)
            test_dual_region_screen_backend(CuArray)
        end
        @testset "Ordered residual pivots" begin
            rng = Xoshiro(7183)
            A, P = randn(rng, 64, 4), randn(rng, 60, 4)
            rows, J = collect(1:64), [2, 17, 31, 8, 21, 4]
            L = randn(rng, ComplexF64, length(J), 4)
            rot = (; ids=vcat(2:2:60, 1:2:59), nb=30, nr=30)
            weights = vcat(fill(0.42 / rot.nb, rot.nb), fill(0.58 / rot.nr, rot.nr))
            truth = cis.(2π .* (A * transpose(P)))
            H = truth[:, rot.ids]
            span = ComplexF64.(ComplexF32.(truth[:, J] * L))
            expected = Int[]
            # Rebuild the orthogonal projector after every pick, including both
            # eighth-iteration norm refreshes of the incremental GPU update.
            for _ in 1:20
                Q = Matrix(qr(span).Q)
                scores = weights .* vec(sum(abs2, H - Q * (Q' * H); dims=1))
                pivot = rot.ids[argmax(scores)]
                push!(expected, pivot)
                span = hcat(span, @view truth[:, pivot])
            end
            args = (CuArray(A), CuArray(P), J, CuArray(L), rows, rot, 20)
            @test HighOrderMRI._dual_region_extra_voxels(args...) == expected
            @test HighOrderMRI._dual_region_extra_voxels(args...; reuse_outer_product=true) == expected
        end
    end
end
