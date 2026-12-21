using Random
using Test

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
