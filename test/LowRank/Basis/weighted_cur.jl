@testset "Weighted CUR sampling and physical panels" begin
    MRI = HighOrderMRI
    roi = MRI._weighted_cur_roi(Float32[-3, 1, 3, 0, -3, 2], 0.3)
    @test roi == [1, 3]
    @test MRI._weighted_cur_roi(zeros(Float32, 201), 0.01) == [1, 2, 3]
    @test_throws ArgumentError MRI._weighted_cur_roi(Float32[NaN, 1, 2], 0.3)
    @test_throws ArgumentError MRI._weighted_cur_roi(Float32[Inf, 1, 2], 0.3)
    @test_throws ArgumentError MRI._weighted_cur_roi(zeros(Float32, 6), 1.0)
    @test_throws ArgumentError MRI._weighted_cur_roi(zeros(Float32, 2), 0.9)

    nt, nv = 230, 89
    roi = collect(1:4:nv)
    offsets = [1, 105, 173, 231]
    design = MRI._weighted_cur_panels(nt, nv, roi, offsets; seed=242)
    dev, audit = design.development, design.audit
    @test propertynames(dev) == propertynames(audit) == (:rows, :voxels, :nb, :weights)
    @test design == MRI._weighted_cur_panels(nt, nv, reverse(roi), offsets; seed=242)
    @test design != MRI._weighted_cur_panels(nt, nv, roi, offsets; seed=2421)
    @test allunique(design.blocked_rows) && allunique(design.blocked_voxels)
    @test isdisjoint(dev.rows, audit.rows) && isdisjoint(dev.voxels, audit.voxels)
    @test sum(dev.weights) ≈ sum(audit.weights) ≈ 1
    @test isdisjoint(design.blocked_rows, [1,104,105,172,173,230])
    @test design.local_panels.endpoints.rows == [1,104,105,172,173,230]
    @test design.local_panels.tail.rows == [104,172,230]
    @test design.local_panels.endpoints.voxels == audit.voxels
    @test design.independence.interior_population == 224
    @test design.independence.local_scope === :operational

    sel = MRI._weighted_cur_samples(nt, nv, roi; time_samples=71, space_samples=31, seed=242,
        design.blocked_rows, design.blocked_voxels)
    @test length(sel.t) == 71 && length(sel.j) == 31
    @test allunique(sel.t) && allunique(sel.j)
    @test isdisjoint(sel.t, design.blocked_rows) && isdisjoint(sel.j, design.blocked_voxels)
    @test sel.nr == 8 && sel.nb == 23
    @test sum(sel.wt) ≈ 1 && length(unique(sel.wt)) > 1
    @test sum(sel.wv[sel.nb+1:end]) ≈ length(roi)/nv + 0.25
    @test sum(sel.wv) ≈ 1.25

    equal = MRI._weighted_cur_samples(nt, nv, roi; time_samples=71, space_samples=31, seed=242,
        design.blocked_rows, design.blocked_voxels, roi_weight=0)
    @test equal.t == sel.t && equal.j == sel.j && equal.wt == sel.wt
    @test sum(equal.wv[sel.nb+1:end]) ≈ length(roi)/nv
    @test sum(equal.wv) ≈ 1

    # Independently reconstruct the original materialized eligible domains.
    pool = setdiff(1:nt, design.blocked_rows)
    cuts = [i * length(pool) ÷ 71 for i in 0:71]
    rng = Random.Xoshiro(242 + 101)
    @test sel.t == [pool[rand(rng, cuts[i]+1:cuts[i+1])] for i in 1:71]
    function historical_draw(pool, count, seed)
        r = Random.Xoshiro(seed)
        a = Set{Int}()
        for k in max(1, length(pool)-1024+1):length(pool)
            j = rand(r, 1:k)
            push!(a, j in a ? k : j)
        end
        ordered = Random.shuffle!(r, pool[sort!(collect(a))])
        return sort!(ordered[1:count])
    end
    bg = setdiff(1:nv, union(roi, design.blocked_voxels))
    hi = setdiff(roi, design.blocked_voxels)
    @test sel.j == vcat(historical_draw(bg, 23, 443), historical_draw(hi, 8, 454))
    @test MRI._weighted_cur_samples(nt, nv, roi; time_samples=71, space_samples=31,
        design.blocked_rows, design.blocked_voxels, samples=sel) == sel
    @test_throws ArgumentError MRI._weighted_cur_samples(nt, nv, roi;
        blocked_rows=[first(sel.t)], samples=sel)
    @test_throws ArgumentError MRI._weighted_cur_samples(nt, nv, roi;
        samples=merge(sel, (;wt=fill(-1, length(sel.t)))))
    @test_throws ArgumentError MRI._weighted_cur_samples(nt, nv, roi; roi_weight=-0.25)

    tiny = MRI._weighted_cur_panels(4, 6, [1,2,3], [1,5])
    small = MRI._weighted_cur_samples(4, 6, [1,2,3]; tiny.blocked_rows, tiny.blocked_voxels)
    @test small.t == [1, 4] && length(small.j) == 2
    @test tiny.local_panels.endpoints.rows == [1, 4] && tiny.local_panels.tail.rows == [4]
    @test_throws ArgumentError MRI._weighted_cur_panels(4, 6, [1,2], [1,5])
    @test_throws ArgumentError MRI._weighted_cur_panels(3, 6, [1,2,3], [1,4])
    @test_throws ArgumentError MRI._weighted_cur_panels(4, 6, [1,2,3], [1,4])
    @test_throws ArgumentError MRI._weighted_cur_panels(4, 6, [1,1,3], [1,5])
    @test MRI._weighted_cur_panels(nt, nv, roi, offsets; panels=design) == design
    @test_throws ArgumentError MRI._weighted_cur_panels(nt, nv, roi, offsets;
        panels=merge(design, (;audit=dev)))
    bad_audit = merge(audit, (;voxels=reverse(audit.voxels)))
    @test_throws ArgumentError MRI._weighted_cur_panels(nt, nv, roi, offsets;
        panels=merge(design, (;audit=bad_audit)))
    bad_local = merge(design.local_panels, (;tail=dev))
    @test_throws ArgumentError MRI._weighted_cur_panels(nt, nv, roi, offsets;
        panels=merge(design, (;local_panels=bad_local)))
end


@testset "Weighted CUR cross and rounded weighted F0" begin
    MRI = HighOrderMRI
    rng = Random.Xoshiro(243)
    A = randn(rng, Float32, 21, 4) .* 0.2f0
    P = randn(rng, Float32, 65, 4) .* 0.4f0
    t = [1, 3, 4, 8, 10, 11, 16, 17, 21]
    j = [2, 6, 10, 18, 30, 43, 49]
    r = 4
    wt = [0.01, 0.03, 0.25, 0.04, 0.06, 0.19, 0.17, 0.12, 0.13]
    wv = [0.08, 0.18, 0.07, 0.16, 0.50, 0.12, 0.14]
    H = cispi.(2 .* (Float64.(A) * transpose(Float64.(P))))
    for h in (H,
        cispi.(2 .* (Float64.(A[:,1:1]) * transpose(Float64.(P[:,1:1])))),
        ones(ComplexF64, size(H)))
        x = h[t,j]
        weighted = Diagonal(sqrt.(wt)) * x * Diagonal(sqrt.(wv))
        cor = MRI._weighted_cur_cross_svd(x, wt, wv)
        ref = svd(weighted)
        rr = min(r, cor.resolved_rank)
        @test cor.factor.S ≈ ref.S
        @test cor.factor.U * Diagonal(cor.factor.S) * cor.factor.Vt ≈ weighted
        @test cor.resolved_rank == count(>(first(cor.factor.S)*1e-10), cor.factor.S)
        L = MRI._weighted_cur_time_map(cor, rr)
        @test Matrix(qr(L).Q)[:,1:rr] * Matrix(qr(L).Q)[:,1:rr]' ≈
            Matrix(qr(Diagonal(sqrt.(wv)) * ref.V[:,1:rr]).Q)[:,1:rr] *
            Matrix(qr(Diagonal(sqrt.(wv)) * ref.V[:,1:rr]).Q)[:,1:rr]'
        Q = ComplexF32.(h[:,j] * L)
        fit = MRI._weighted_cur_fit_map(Q[t,:], wt)
        Qw = Diagonal(sqrt.(wt)) * ComplexF64.(Q[t,:])
        co = adjoint(pinv(Qw; rtol=1e-10) * Diagonal(sqrt.(wt)))
        @test fit.info.numerical_rank == rr
        @test fit.map ≈ co rtol=1e-12
        S = h[t,:]' * fit.map
        @test Q * S' ≈ Q * (co' * h[t,:]) rtol=1e-12
        prediction = Q * ComplexF32.(S)'
        packed = MRI._packed_spatial_pack(ComplexF32.(S))
        probe = [2, 7, 31, 32, 33, 34, 48, 65]
        @test Q * MRI._packed_spatial_block(packed, probe)' ≈ prediction[:,probe] rtol=5e-7
        if rr > 1
            @test norm(Q * S' - Q * ((h[t,:]') * pinv(ComplexF64.(Q[t,:]))')') > 1e-3
            @test norm(Q * S' - Q * (transpose(h[t,:]) * fit.map)') > 0.1
        end
    end

    Z = zeros(ComplexF64, 4, 3)
    @test MRI._weighted_cur_cross_svd(Z, ones(4), ones(3)).resolved_rank == 0
    @test MRI._weighted_cur_fit_map(ComplexF32.(Z), ones(4)).map === nothing
    D = Matrix(Diagonal(ComplexF64[1, 2e-10im, 5e-11]))
    near = MRI._weighted_cur_cross_svd(D, ones(3), ones(3))
    @test near.resolved_rank == 2
    @test_throws ArgumentError MRI._weighted_cur_time_map(near, 0)
    @test_throws ArgumentError MRI._weighted_cur_time_map(near, 3)
    fit = MRI._weighted_cur_fit_map(ComplexF32.(D), ones(3))
    @test fit.map === nothing && fit.info.numerical_rank == 2
    @test MRI._weighted_cur_cross_svd(ones(ComplexF64, 3, 2), [0.0, 2.0, 1.0], [0.0, 1.0]).resolved_rank == 1
    @test_throws DimensionMismatch MRI._weighted_cur_cross_svd(D, [1,2], ones(3))
    @test_throws ArgumentError MRI._weighted_cur_cross_svd(D, [1,0,-1], ones(3))
    @test_throws ArgumentError MRI._weighted_cur_cross_svd(D, ones(3), zeros(3))
    D[3,2] = Inf
    @test_throws ArgumentError MRI._weighted_cur_cross_svd(D, ones(3), ones(3))
    @test_throws ArgumentError MRI._weighted_cur_fit_map(ComplexF32.(D), ones(3))
    @test_throws MethodError MRI._weighted_cur_fit_map(D, ones(3))
end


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
