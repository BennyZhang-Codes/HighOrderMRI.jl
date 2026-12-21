# Sampling constants and draw order follow the frozen Dec 4 implementation.
# NumPy supplies only the seeded PCG64 index draws; phase geometry and linear
# algebra remain in Julia, on the same Array/CuArray backend as the inputs.
_dual_region_rng(seed::Integer) = pyimport("numpy").random.default_rng(seed)

function _dual_region_choice(rng, sites, count::Integer; probabilities=nothing)
    0 <= count <= length(sites) || throw(ArgumentError("Sample count exceeds the available population"))
    return convert(Vector{Int}, rng.choice(collect(sites), count;
        replace=false, p=probabilities))
end

# Preserve NumPy linspace's FP64 interpolation and floor before converting its
# zero-based ordinals. Integer division can differ at interior floating ties.
function _dual_region_linspace_ids(first_id::Integer, last_id::Integer, count::Integer)
    count >= 2 || throw(ArgumentError("Index interpolation requires two endpoints"))
    start = Float64(first_id - 1)
    step = Float64(last_id - first_id) / (count - 1)
    ids = [floor(Int, start + j * step) + 1 for j in 0:count-1]
    ids[end] = last_id
    return ids
end

_dual_region_backend(::AbstractArray, values) = Array(values)
_dual_region_backend(::CuArray, values) = CuArray(values)

_dual_region_sampling_eigen(gram::Array) =
    eigen(Hermitian(gram, :L); alg=LinearAlgebra.DivideAndConquer())
_dual_region_sampling_eigen(gram::CuArray) = eigen(Hermitian(gram, :L))

"""Evaluate the positive physical phase in FP64 on the input array backend."""
function _dual_region_phase(a::AbstractMatrix, p::AbstractMatrix)
    size(a, 2) == size(p, 2) || throw(DimensionMismatch("Phase feature dimensions differ"))
    θ = (2π) .* (Float64.(a) * transpose(Float64.(p)))
    return complex.(cos.(θ), sin.(θ))
end

function _dual_region_offsets(offsets, nt=nothing)
    offsets isa AbstractVector{<:Integer} ||
        throw(ArgumentError("Readout offsets must be an integer vector"))
    boundaries = Int.(collect(offsets))
    length(boundaries) >= 2 && first(boundaries) == 1 && all(>(0), diff(boundaries)) ||
        throw(ArgumentError("Supply one positive-length interval per readout, starting at one"))
    isnothing(nt) || last(boundaries) == nt + 1 ||
        throw(ArgumentError("Readout offsets must cover every ADC sample exactly"))
    return boundaries
end

# Both callers validate the voxel bounds before taking the complement.
function _dual_region_available_voxels(nv::Integer, excluded)
    blocked = issorted(excluded) ? excluded : sort!(collect(excluded))
    available = Int[]
    sizehint!(available, max(0, nv - length(blocked)))
    first_available = 1
    for voxel in blocked
        append!(available, first_available:voxel-1)
        first_available = voxel + 1
    end
    append!(available, first_available:nv)
    return available
end

"""Return four disjoint spatial and ADC panels, using one-based ordinals.

The ROI and background counts and the weighted interior time strata are the
frozen prospective design. Readout endpoints remain available for training.
"""
function _dual_region_split(nv::Integer, roi, offsets)
    boundaries = _dual_region_offsets(offsets)
    roi isa AbstractVector{<:Integer} || throw(ArgumentError("ROI sites must be an integer vector"))
    sites = sort!(Int.(collect(roi)))
    length(sites) >= 5 && length(unique(sites)) == length(sites) &&
        first(sites) >= 1 && last(sites) <= nv ||
        throw(ArgumentError("A split requires unique, in-mask ROI voxels and at least five sites"))
    background = _dual_region_available_voxels(nv, sites)
    length(background) >= 5 || throw(ArgumentError("Insufficient distinct background sites"))
    prefixes = (:dev, :dev2, :audit, :audit2)
    result = Dict{Symbol,Any}()
    rng = _dual_region_rng(12604191)
    for (name, population, requested) in ((:bg, background, 1536), (:roi, sites, 384))
        count = min(requested, max(1, length(population) ÷ 10))
        panels = _dual_region_choice(rng, population, 4count)
        for (j, prefix) in enumerate(prefixes)
            result[Symbol(prefix, :_, name)] = sort!(panels[(j-1)*count+1:j*count])
        end
    end
    interiors = max.(diff(boundaries) .- 2, 0)
    usable = ifelse.(interiors .>= 8, interiors, 0)
    any(>(0), usable) ||
        throw(ArgumentError("Readout interiors too short for four disjoint time panels"))
    fraction = usable ./ Float64(sum(usable))
    counts = min.(max.(round.(Int, 3072 .* fraction), 1), usable .÷ 8)
    rows = [Int[] for _ in prefixes]
    weights = Float64[]
    for (start, stop, bins) in zip(boundaries[1:end-1], boundaries[2:end], counts)
        iszero(bins) && continue
        edges = _dual_region_linspace_ids(start + 1, stop - 1, bins + 1)
        for (lo, hi) in zip(edges[1:end-1], edges[2:end])
            picked = _dual_region_choice(rng, lo:hi-1, 4)
            for (destination, index) in zip(rows, picked)
                push!(destination, index)
            end
            push!(weights, hi - lo)
        end
    end
    weights ./= sum(weights)
    for (prefix, ids) in zip(prefixes, rows)
        result[Symbol(prefix, :_rows)] = ids
        result[Symbol(prefix, :_row_weights)] = copy(weights)
    end
    names = Tuple(Symbol(prefix, :_, group) for prefix in prefixes
        for group in (:bg, :roi, :rows, :row_weights))
    return NamedTuple{names}(Tuple(result[name] for name in names))
end

function _dual_region_stratified(rows, roi, nb::Integer, nr::Integer, rng; score=nothing)
    issorted(rows) || throw(ArgumentError("Spatial reservoir must be sorted"))
    high = in.(rows, Ref(Set(roi)))
    groups = (rows[.!high], rows[high])
    selected = Vector{Int}[]
    for (group, requested) in zip(groups, (nb, nr))
        count = min(requested, length(group))
        count > 0 || throw(ArgumentError("No training points left in one spatial stratum"))
        probabilities = nothing
        if !isnothing(score)
            length(score) == length(rows) || throw(DimensionMismatch("Spatial scores do not cover the reservoir"))
            energy = max.(Float64.(score[searchsortedfirst.(Ref(rows), group)]), 0)
            if sum(energy) > 0
                probabilities = .45 / length(energy) .+ .55 .* energy ./ sum(energy)
            end
        end
        push!(selected, _dual_region_choice(rng, group, count; probabilities))
    end
    return (ids=vcat(selected...), nb=length(selected[1]), nr=length(selected[2]))
end

function _dual_region_allocate(sizes, weights, counts, total::Integer)
    allocated = copy(counts)
    while total > sum(allocated)
        room = sizes .- allocated
        probabilities = ifelse.(room .> 0, weights, 0.0)
        iszero(sum(probabilities)) && break
        share = (total - sum(allocated)) .* probabilities ./ sum(probabilities)
        increment = min.(room, trunc.(Int, share))
        if sum(increment) > 0
            allocated .+= increment
        else
            order = sortperm(share; rev=true, alg=MergeSort)
            allocated[order[1:total-sum(allocated)]] .+= 1
        end
    end
    return allocated
end

"""Sample unreserved ADC sites by readout size and measured physical phase arc."""
function _dual_region_time_points(offsets, blocked, arc, target::Integer,
    seed::Integer; endpoints=true)
    boundaries = _dual_region_offsets(offsets, length(arc))
    target >= 0 || throw(ArgumentError("ADC target must be nonnegative"))
    all(i -> 1 <= i <= length(arc), blocked) || throw(ArgumentError("Reserved ADC index is out of range"))
    all(x -> isfinite(x) && x >= 0, arc) || throw(ArgumentError("Physical phase arc must be finite and nonnegative"))
    rng = _dual_region_rng(seed)
    valid = trues(length(arc))
    valid[blocked] .= false
    ids = [findall(@view valid[a:b-1]) .+ (a-1)
        for (a, b) in zip(boundaries[1:end-1], boundaries[2:end])]
    sizes = length.(ids)
    sum(sizes) > 0 || throw(ArgumentError("No training ADC samples remain"))
    initial = min.(sizes, endpoints ? 2 : 1)
    total = min(sum(sizes), max(sum(initial), target))
    lengths = [sum(arc[points]) for points in ids]
    mass = sizes ./ sum(sizes)
    sum(lengths) > 0 && (mass = .5 .* mass .+ .5 .* lengths ./ sum(lengths))
    counts = _dual_region_allocate(sizes, mass, initial, total)
    sampled = Int[]
    for (points, count) in zip(ids, counts)
        iszero(count) && continue
        if count >= length(points)
            append!(sampled, points)
            continue
        end
        edge = endpoints ? points[[1, end]] : Int[]
        inner = endpoints ? points[2:end-1] : points
        count_inner = count - length(edge)
        append!(sampled, edge)
        if count_inner > 0
            a = arc[inner]
            w = fill(1 / length(inner), length(inner))
            sum(a) > 0 && (w = .5 .* w .+ .5 .* a ./ sum(a))
            cdf = cumsum(w)
            cdf[end] = 1.0
            draws = convert(Vector{Float64}, rng.random(count_inner))
            quantiles = ((0:count_inner-1) .+ draws) ./ count_inner
            indices = unique(searchsortedfirst.(Ref(cdf), quantiles))
            if length(indices) < count_inner
                left = setdiff(1:length(inner), indices)
                extra = _dual_region_choice(rng, left, count_inner-length(indices);
                    probabilities=w[left] ./ sum(w[left]))
                append!(indices, extra)
            end
            append!(sampled, inner[indices])
        end
    end
    sort!(sampled)
    length(unique(sampled)) == length(sampled) == total && !any(in(Set(blocked)), sampled) ||
        error("Physical ADC sampling violated its disjoint population contract")
    return sampled
end

"""Construct the frozen bounded spatial reservoir and measured-phase ADC pools."""
function _dual_region_physical_design(A, P, roi, offsets, excluded_v, excluded_t)
    _dual_region_offsets(offsets, size(A, 1))
    size(A, 2) == size(P, 2) || throw(DimensionMismatch("Phase feature dimensions differ"))
    all(i -> 1 <= i <= size(P, 1), excluded_v) || throw(ArgumentError("Reserved voxel index is out of range"))
    rng = _dual_region_rng(3072124)
    available = _dual_region_available_voxels(size(P, 1), excluded_v)
    reservoir = sort!(_dual_region_stratified(available, roi, 16384, 6000, rng).ids)
    landmarks = _dual_region_time_points(offsets, excluded_t, ones(size(A, 1)), 192, 19121;
        endpoints=false)
    if length(landmarks) > 192
        landmarks = landmarks[_dual_region_linspace_ids(1, length(landmarks), 192)]
    end
    h = _dual_region_phase(A[landmarks, :], P[reservoir, :])
    mass = length(roi) / size(P, 1)
    high = in.(reservoir, Ref(Set(roi)))
    weights = _dual_region_backend(h, ifelse.(high,
        (mass+.25)/count(high), (1-mass)/count(.!high)))
    decomposition = _dual_region_sampling_eigen((h .* reshape(weights, 1, :)) * h')
    λ = Array(decomposition.values)
    keep = findall(>(λ[end] * 1e-9), λ)
    roots = _dual_region_backend(h, sqrt.(λ[keep]))
    coordinates = (decomposition.vectors[:, keep]' * h) ./ reshape(roots, :, 1)
    leverage = vec(Array(sum(abs2, coordinates; dims=1)))
    probes = _dual_region_stratified(reservoir, roi, 512, 256, rng; score=leverage)
    train = _dual_region_stratified(reservoir, roi, 4608, 2048, rng; score=leverage)
    rot = _dual_region_stratified(reservoir, roi, 3968, 3200, rng; score=leverage)
    pool = _dual_region_stratified(reservoir, roi, 8192, 2048, rng; score=leverage).ids
    sampled = Float64.(P[probes.ids, :])
    propagation = transpose(sampled) * sampled / length(probes.ids)
    arc_device = similar(A, Float64, size(A, 1))
    fill!(arc_device, 0)
    for start in 2:65536:size(A, 1)
        stop = min(start + 65535, size(A, 1))
        delta = Float64.(A[start:stop, :]) .- Float64.(A[start-1:stop-1, :])
        arc_device[start:stop] .= sqrt.(max.(vec(sum((delta * propagation) .* delta; dims=2)), 0))
    end
    arc = Array(arc_device)
    arc[offsets[1:end-1]] .= 0
    candidates = _dual_region_time_points(offsets, excluded_t, arc, 4096, 420913)
    return (; probes, train, rot, pool, candidates, arc, reservoir, landmarks)
end

function _dual_region_adc_qr(A, P, probes, roi_fraction, candidates, k::Integer)
    1 <= k <= length(candidates) || throw(ArgumentError("ADC rank must lie in the candidate population"))
    ids, nb, nr = probes
    nb > 0 && nr > 0 || throw(ArgumentError("ADC probes require both spatial strata"))
    weights = _dual_region_backend(A,
        vcat(fill((1-roi_fraction)/nb, nb), fill((roi_fraction+.25)/nr, nr)))
    y = _dual_region_phase(A[candidates, :], P[ids, :]) .* reshape(sqrt.(weights), 1, :)
    decomposition = _dual_region_sampling_eigen(Array(y' * y))
    λ, vectors = decomposition.values, decomposition.vectors
    width = min(k, length(λ))
    selected = length(λ)-width+1:length(λ)
    remainder = vectors[:, selected] ./ reshape(max.(λ[selected], λ[end]*1e-14).^.25, 1, :)
    embedded = Array(y * _dual_region_backend(y, remainder))
    priority = qr(Matrix(embedded'), ColumnNorm()).p
    return candidates[priority[1:k]]
end

function _dual_region_voxel_qr(A, P, roi, I, mapping, pool, count_sites::Integer)
    1 <= count_sites <= length(pool) || throw(ArgumentError("Voxel count must lie in the candidate population"))
    high = in.(pool, Ref(Set(roi)))
    any(high) && any(.!high) || throw(ArgumentError("Voxel pool requires both spatial strata"))
    z = _dual_region_phase(-P[pool, :], A[I, :]) * mapping
    fraction = length(roi) / size(P, 1)
    weights = _dual_region_backend(z, ifelse.(high,
        (fraction+.25)/count(high), (1-fraction)/count(.!high)))
    weighted = z .* reshape(sqrt.(weights), :, 1)
    priority = qr(Matrix(Array(weighted)'), ColumnNorm()).p
    ncore = min(count_sites, size(z, 2))
    core = priority[1:ncore]
    remaining = setdiff(1:length(pool), core)
    nfill = min(length(remaining), count_sites-ncore)
    iszero(nfill) && return pool[core]
    measure = vec(Array(sum(abs2, weighted; dims=2)))[remaining]
    probabilities = sum(measure) > 0 ?
        .25 / length(remaining) .+ .75 .* measure ./ sum(measure) : nothing
    extra = _dual_region_choice(_dual_region_rng(5120763), remaining, nfill; probabilities)
    return pool[vcat(core, extra)]
end
