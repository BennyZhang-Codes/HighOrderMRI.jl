import Random

"""Select the largest absolute masked B0 values, breaking ties by voxel ordinal."""
function _weighted_cur_roi(fieldmap::AbstractVector{<:Real}, fraction::Real)
    isfinite(fraction) && 0 < fraction < 1 ||
        throw(ArgumentError("roi_fraction must lie in (0,1)"))
    all(isfinite, fieldmap) || throw(ArgumentError("The masked fieldmap must be finite"))
    n = length(fieldmap)
    n > 1 || throw(ArgumentError("Weighted CUR requires at least two masked voxels"))
    count = fraction == 0.01 ? cld(n, 100) : ceil(Int, fraction * n)
    count < n || throw(ArgumentError("The requested ROI leaves no background voxels"))
    return sort!(partialsortperm(fieldmap, 1:count; by=x -> -abs(x)))
end

function _weighted_cur_indices(ids, n, label; allow_empty=false)
    ids isa AbstractVector{<:Integer} ||
        throw(ArgumentError("$label must be an integer vector of one-based indices"))
    (allow_empty || !isempty(ids)) && all(i -> 1 <= i <= n, ids) && allunique(ids) ||
        throw(ArgumentError("$label must contain distinct indices within 1:$n"))
    return Int.(collect(ids))
end

# Map sorted eligible ordinals into physical indices without storing the
# complete pool. Both the temporal and background pools may contain millions.
function _weighted_cur_complement_indices(positions, blocked)
    result = Vector{Int}(undef, length(positions))
    skipped = 0
    for (k, p) in pairs(positions)
        while skipped < length(blocked) && blocked[skipped+1] <= p + skipped
            skipped += 1
        end
        result[k] = p + skipped
    end
    return result
end

# Floyd sampling followed by the original shuffle reproduces the historical
# ordering. The final caller sorts within each spatial stratum.
function _weighted_cur_draw(n, count, rng)
    positions = Set{Int}()
    for right in n-count+1:n
        pick = rand(rng, 1:right)
        push!(positions, pick in positions ? right : pick)
    end
    return sort!(collect(positions))
end

function _weighted_cur_spatial_weights(nb, nr, mass, roi_weight)
    nb > 0 && nr > 0 || throw(ArgumentError("Weighted CUR requires both spatial strata"))
    isfinite(mass) && 0 < mass < 1 || throw(ArgumentError("Invalid ROI population mass"))
    isfinite(roi_weight) && roi_weight >= 0 ||
        throw(ArgumentError("roi_weight must be finite and nonnegative"))
    # Preserve the historic weights (sum 1 + roi_weight). The normalized
    # objective differs only by this common factor.
    return vcat(fill((1 - Float64(mass))/nb, nb),
        fill((Float64(mass) + Float64(roi_weight))/nr, nr))
end

function _weighted_cur_time_draw(population_size, blocked, target, rng)
    available = population_size - length(blocked)
    available > 0 || throw(ArgumentError("No ADC samples remain for weighted CUR"))
    count = min(available, target)
    cut = [i * available ÷ count for i in 0:count]
    ordinals = [rand(rng, cut[i]+1:cut[i+1]) for i in 1:count]
    return (; rows=_weighted_cur_complement_indices(ordinals, blocked),
        weights=diff(cut) ./ available)
end

function _weighted_cur_space_quotas(background, region, target)
    background > 0 && region > 0 && target >= 2 ||
        throw(ArgumentError("At least one background and one ROI training voxel are required"))
    n = min(target, background + region)
    nr = clamp(round(Int, n/4), max(1, n-background), min(region, n-1))
    return n - nr, nr
end

function _weighted_cur_host_weights(weights, n, label)
    weights isa AbstractVector{<:Real} && length(weights) == n ||
        throw(DimensionMismatch("$label must have one real weight per index"))
    w = Float64.(Array(weights))
    all(x -> isfinite(x) && x >= 0, w) && any(>(0), w) && isfinite(sum(w)) ||
        throw(ArgumentError("$label must be finite, nonnegative and have positive mass"))
    return w
end

"""
    _weighted_cur_samples(nt, nv, roi; ...)

Draw one ADC in each contiguous equal-count stratum of the eligible ordered
population. Draw approximately a quarter of the spatial anchors from the ROI.
The optional internal `samples=(;t,j,wt,wv)` preserves historical indices,
order, and weights. Reserved ADC or voxel indices cannot appear in training.
"""
function _weighted_cur_samples(nt::Integer, nv::Integer, roi;
    time_samples::Int=1024, space_samples::Int=512, roi_weight::Real=0.25,
    seed::Int=1234, blocked_rows=Int[], blocked_voxels=Int[], samples=nothing,
)
    nt > 0 && nv > 1 || throw(ArgumentError("Weighted CUR requires ADC samples and masked voxels"))
    time_samples > 0 && space_samples >= 2 ||
        throw(ArgumentError("Weighted CUR requires positive time and at least two spatial samples"))
    isfinite(roi_weight) && roi_weight >= 0 ||
        throw(ArgumentError("roi_weight must be finite and nonnegative"))
    roi = sort!(_weighted_cur_indices(roi, nv, "ROI"))
    length(roi) < nv || throw(ArgumentError("The ROI leaves no background voxels"))
    blocked_t = sort!(_weighted_cur_indices(blocked_rows, nt, "Reserved ADCs"; allow_empty=true))
    blocked_v = _weighted_cur_indices(blocked_voxels, nv, "Reserved voxels"; allow_empty=true)
    excluded_bg = sort!(union(roi, blocked_v))
    eligible_roi = setdiff(roi, blocked_v)
    available_rows = nt - length(blocked_t)
    available_bg = nv - length(excluded_bg)
    available_roi = length(eligible_roi)
    if isnothing(samples)
        time = _weighted_cur_time_draw(nt, blocked_t, time_samples, Random.Xoshiro(seed+101))
        nb, nr = _weighted_cur_space_quotas(available_bg, available_roi, space_samples)
        n = nb + nr
        draw_background = Random.Xoshiro(seed+201)
        draw_roi = Random.Xoshiro(seed+212)
        b = _weighted_cur_draw(available_bg, min(available_bg, max(n,1024)), draw_background)
        r = _weighted_cur_draw(available_roi, min(available_roi, max(n,1024)), draw_roi)
        Random.shuffle!(draw_background, b)
        Random.shuffle!(draw_roi, r)
        bg = _weighted_cur_complement_indices(sort!(b[1:nb]), excluded_bg)
        j = vcat(bg, eligible_roi[sort!(r[1:nr])])
        return (; t=time.rows, j, wt=time.weights,
            wv=_weighted_cur_spatial_weights(nb,nr,length(roi)/nv,roi_weight),
            nb, nr, available_rows, available_bg, available_roi)
    end

    all(name -> hasproperty(samples, name), (:t,:j,:wt,:wv)) ||
        throw(ArgumentError("Injected samples must provide t, j, wt and wv"))
    t = _weighted_cur_indices(samples.t, nt, "Training ADCs")
    j = _weighted_cur_indices(samples.j, nv, "Training voxels")
    isdisjoint(t, blocked_t) && isdisjoint(j, blocked_v) ||
        throw(ArgumentError("Injected training samples overlap a reserved support"))
    wt = _weighted_cur_host_weights(samples.wt, length(t), "Time weights")
    wv = _weighted_cur_host_weights(samples.wv, length(j), "Space weights")
    nr = count(in(Set(roi)), j)
    nb = length(j) - nr
    nb > 0 && nr > 0 || throw(ArgumentError("Injected training must contain both spatial strata"))
    return (; t, j, wt, wv, nb, nr, available_rows, available_bg, available_roi)
end

function _weighted_cur_local_rows(boundaries)
    endpoints = sort!(unique(vcat(boundaries[1:end-1], boundaries[2:end] .- 1)))
    tails = Int[]
    for (lo, stop) in zip(boundaries[1:end-1], boundaries[2:end])
        keep = max(1, (stop-lo) ÷ 100)
        append!(tails, stop-keep:stop-1)
    end
    return (; endpoints, tail=tails)
end

function _weighted_cur_body_panels(nt, edges, rng)
    available = nt - length(edges)
    available >= 2 ||
        throw(ArgumentError("Weighted CUR requires two distinct interior ADC samples for development and audit"))
    count = min(512, max(1, available ÷ 4))
    cuts = [i * available ÷ count for i in 0:count]
    development, audit = Int[], Int[]
    for i in 1:count
        lo, hi = cuts[i] + 1, cuts[i+1]
        a, b = rand(rng, lo:hi), rand(rng, lo:hi-1)
        push!(development, a)
        push!(audit, b + (b >= a))
    end
    weights = diff(cuts) ./ available
    return (; development=(rows=_weighted_cur_complement_indices(development,edges), weights),
        audit=(rows=_weighted_cur_complement_indices(audit,edges), weights=copy(weights)))
end

function _weighted_cur_panel(panel, nt, nv, roi, label)
    all(name -> hasproperty(panel, name), (:rows,:voxels,:nb,:weights)) ||
        throw(ArgumentError("$label must provide rows, voxels, nb and weights"))
    rows = _weighted_cur_indices(panel.rows, nt, "$label ADCs")
    voxels = _weighted_cur_indices(panel.voxels, nv, "$label voxels")
    nb = panel.nb
    nb isa Integer && 0 < nb < length(voxels) &&
        all(!in(roi), view(voxels, 1:nb)) && all(in(roi), view(voxels, nb+1:length(voxels))) ||
        throw(ArgumentError("$label must list background before ROI, with both strata nonempty"))
    weights = _weighted_cur_host_weights(panel.weights, length(rows), "$label time weights")
    isapprox(sum(weights), 1; rtol=1e-12, atol=1e-12) ||
        throw(ArgumentError("$label time weights must sum to one"))
    return (; rows, voxels, nb=Int(nb), weights)
end

"""
    _weighted_cur_panels(nt, nv, roi, offsets; seed, panels=nothing)

Reserve disjoint interior time and spatial axes for development and audit.
The diagnostic endpoint and tail panels use the reserved audit voxels, with
operational time support. Local ADCs can overlap training or development.
"""
function _weighted_cur_panels(nt::Integer, nv::Integer, roi, offsets;
    seed::Int=1234, panels=nothing,
)
    boundaries = _dual_region_offsets(offsets, nt)
    roi = sort!(_weighted_cur_indices(roi, nv, "ROI"))
    nbg, nro = nv - length(roi), length(roi)
    nbg >= 3 && nro >= 3 ||
        throw(ArgumentError("Weighted CUR requires three background and three ROI voxels for disjoint training, development and audit"))
    local_rows = _weighted_cur_local_rows(boundaries)
    if isnothing(panels)
        body = _weighted_cur_body_panels(nt, local_rows.endpoints, Random.Xoshiro(seed+31))
        nb = min(384, max(1, nbg ÷ 4))
        nr = min(128, max(1, nro ÷ 4))
        rng = Random.Xoshiro(seed+41)
        b = Random.shuffle!(rng, _weighted_cur_draw(nbg, 2nb, rng))
        o = Random.shuffle!(rng, _weighted_cur_draw(nro, 2nr, rng))
        make_sites(i) = vcat(_weighted_cur_complement_indices(sort!(b[(i-1)*nb+1:i*nb]),roi),
            roi[sort!(o[(i-1)*nr+1:i*nr])])
        development = (; rows=body.development.rows, voxels=make_sites(1), nb,
            weights=body.development.weights)
        audit = (; rows=body.audit.rows, voxels=make_sites(2), nb, weights=body.audit.weights)
        function sample_local_panel(rows, offset)
            pick = _weighted_cur_time_draw(length(rows), Int[], 256, Random.Xoshiro(seed+offset))
            return (;rows=rows[pick.rows], voxels=audit.voxels, nb, weights=pick.weights)
        end
        local_panels = (; endpoints=sample_local_panel(local_rows.endpoints, 71),
            tail=sample_local_panel(local_rows.tail, 81))
    else
        hasproperty(panels, :development) && hasproperty(panels, :audit) ||
            throw(ArgumentError("Injected panels must provide development and audit"))
        region = Set(roi)
        development = _weighted_cur_panel(panels.development, nt, nv, region, "Development panel")
        audit = _weighted_cur_panel(panels.audit, nt, nv, region, "Audit panel")
        injected = hasproperty(panels,:local_panels) ? panels.local_panels : (;)
        function validate_local_panel(name, eligible)
            panel = get(injected, name, nothing)
            isnothing(panel) && return nothing
            checked = _weighted_cur_panel(panel, nt, nv, region, "Local $name panel")
            issubset(checked.rows, Set(eligible)) ||
                throw(ArgumentError("Local $name panel must use the actual readout $name positions"))
            isdisjoint(checked.voxels, development.voxels) ||
                throw(ArgumentError("Local $name audit voxels overlap development"))
            return checked
        end
        local_panels = (; endpoints=validate_local_panel(:endpoints,local_rows.endpoints),
            tail=validate_local_panel(:tail,local_rows.tail))
    end
    isdisjoint(development.rows, audit.rows) && isdisjoint(development.voxels, audit.voxels) ||
        throw(ArgumentError("Development and audit must have disjoint ADC and voxel axes"))
    isdisjoint(development.rows, local_rows.endpoints) && isdisjoint(audit.rows, local_rows.endpoints) ||
        throw(ArgumentError("The development and audit interior panels must exclude actual endpoints"))
    blocked_rows = sort!(union(development.rows, audit.rows))
    blocked_voxels = sort!(union(development.voxels, audit.voxels,
        (p.voxels for p in local_panels if !isnothing(p))...))
    independence = (; rows=true, voxels=true, scope=:disjoint_interior,
        local_scope=:operational, interior_population=nt-length(local_rows.endpoints),
        endpoint_population=length(local_rows.endpoints), tail_population=length(local_rows.tail))
    return (; development, audit, local_panels, blocked_rows, blocked_voxels, independence)
end
