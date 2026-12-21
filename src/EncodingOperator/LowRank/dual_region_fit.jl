# The sampled physical fit follows the frozen Dec4 numerics.py pipeline.
# Large phase matrices stay on the selected backend. Only sampled Gram matrices
# and their small eigensystems cross to the host.

function _dual_region_eigensystem(gram)
    return eigen(Hermitian(ComplexF64.(Array(gram)), :L);
        alg=LinearAlgebra.DivideAndConquer())
end

function _dual_region_thin_qr(q)
    factor = qr(q)
    vectors = q isa CuArray ? CuArray(factor.Q) : Matrix(factor.Q)
    return vectors, factor.R
end

"""
    _dual_region_parent(A, P, roi, I, rows, train, pool, j, cap)

Whiten the weighted spatial snapshot dictionary and the selected physical
temporal dictionary, then fit their common core. Return selected voxel indices,
the temporal dictionary map, and resolved-dimension diagnostics. `train` stores
`(ids, nb, nr)` with background entries before ROI entries.
"""
function _dual_region_parent(A, P, roi, I, rows, train, pool, j, cap)
    cap > 0 && j > 0 || throw(ArgumentError("parent budgets must be positive"))
    isempty(I) && throw(ArgumentError("the parent requires time anchors"))
    isempty(rows) && throw(ArgumentError("the parent requires training rows"))
    train.nb > 0 && train.nr > 0 || throw(ArgumentError("both training strata must be nonempty"))
    mass = length(roi) / size(P, 1)
    weights = vcat(fill((1 - mass) / train.nb, train.nb),
        fill((mass + 0.25) / train.nr, train.nr))
    root_weights = _dual_region_backend(A, sqrt.(weights))
    basis = transpose(_dual_region_phase(-A[I, :], P[train.ids, :])) .* root_weights
    h = _dual_region_phase(A[rows, :], P[train.ids, :]) .* transpose(root_weights)

    spatial = _dual_region_eigensystem(basis' * basis)
    spatial_keep = findall(>(last(spatial.values) * 4e-14), spatial.values)
    isempty(spatial_keep) && error("the weighted spatial dictionary has no resolved directions")
    values = spatial.values[spatial_keep]
    inverse = _dual_region_backend(A,
        spatial.vectors[:, spatial_keep] ./ transpose(sqrt.(values)))
    # Reuse this projection for voxel selection and the whitened physical core.
    projected = h * (basis * inverse)
    rough_system = _dual_region_eigensystem(projected' * projected)
    rough_width = min(cap, max(length(I) ÷ 2, 1), 120, length(values))
    rough = inverse * _dual_region_backend(A,
        rough_system.vectors[:, end:-1:end-rough_width+1])
    J = _dual_region_voxel_qr(A, P, roi, I, rough, pool, min(j, length(pool)))

    resolved_spatial = findall(>(last(values) * 1e-10), values)
    compressed = projected[:, resolved_spatial]
    columns = _dual_region_phase(A[rows, :], P[J, :]) ./ sqrt(length(rows))
    # One product supplies both the temporal Gram and temporal/core cross terms.
    products = Array(columns' * hcat(columns, compressed))
    temporal = _dual_region_eigensystem(products[:, 1:length(J)])
    resolved_temporal = findall(>(last(temporal.values) * 1e-10), temporal.values)
    isempty(resolved_temporal) && error("the physical temporal dictionary has no resolved directions")
    temporal_inverse = temporal.vectors[:, resolved_temporal] ./
        transpose(sqrt.(temporal.values[resolved_temporal]))
    core = (temporal_inverse' * products[:, length(J)+1:end]) ./ sqrt(length(rows) * 1.25)
    compact = _dual_region_eigensystem(core' * core)
    maximum_rank = min(length(resolved_temporal), length(resolved_spatial), cap,
        count(>(last(compact.values) * 1e-15), compact.values))
    width = max(1, maximum_rank)
    directions = compact.vectors[:, end:-1:end-width+1]
    denominator = max.(compact.values[end:-1:end-width+1], last(compact.values) * 1e-15) .^ 0.25
    left = (temporal_inverse * (core * directions)) ./ transpose(denominator)
    detail = (; J=length(J), target=cap, temporal_resolved=length(resolved_temporal),
        spatial_resolved=length(resolved_spatial), parent_rank=width)
    return J, _dual_region_backend(A, left), detail
end

"""Select weighted residual pivots after projecting out the rounded parent."""
function _dual_region_extra_voxels(A, P, J, L, rows, rot, count; reuse_outer_product::Bool=false)
    count >= 0 || throw(ArgumentError("residual augmentation count must be nonnegative"))
    count == 0 && return Int[]
    q = ComplexF64.(ComplexF32.(_dual_region_phase(A[rows, :], P[J, :]) * L))
    vectors, _ = _dual_region_thin_qr(q)
    truth = _dual_region_phase(A[rows, :], P[rot.ids, :])
    residual = truth - vectors * (vectors' * truth)
    weights = _dual_region_backend(A,
        vcat(fill(0.42 / rot.nb, rot.nb), fill(0.58 / rot.nr, rot.nr)))
    squared_norm = vec(sum(abs2, residual; dims=1))
    selected = Int[]
    limit = maximum(squared_norm) * 1e-16
    outer_product = nothing
    try
        for iteration in 1:min(count, length(rot.ids), max(0, length(rows) - size(q, 2)))
            pivot = Int(argmax(squared_norm .* weights))
            direction = residual[:, pivot]
            n² = sum(abs2, direction)
            n² <= limit && break
            direction ./= sqrt(n²)
            products = direction' * residual
            if reuse_outer_product && residual isa CuArray
                isnothing(outer_product) && (outer_product = similar(residual))
                # Materialize the complex product before subtracting, as in direction * products.
                broadcast!(*, outer_product, direction, products)
                residual .-= outer_product
            else
                residual .-= direction * products
            end
            push!(selected, pivot)
            if iteration % 8 == 0
                squared_norm = vec(sum(abs2, residual; dims=1))
            else
                squared_norm .= max.(squared_norm .- vec(abs2.(products)), 0)
            end
            squared_norm[selected] .= 0
        end
    finally
        isnothing(outer_product) || CUDA.unsafe_free!(outer_product)
    end
    return rot.ids[selected]
end

"""Evaluate the rounded parent followed by unrounded residual phase columns."""
function _dual_region_dictionary(A, P, J, L, U, ids)
    parent = ComplexF64.(ComplexF32.(_dual_region_phase(A[ids, :], P[J, :]) * L))
    isempty(U) && return parent
    return hcat(parent, _dual_region_phase(A[ids, :], P[U, :]))
end

"""Rotate a scale-normalized dictionary using the weighted physical target."""
function _dual_region_rotation(A, P, J, L, U, learn, rot, cap, mass)
    cap > 0 || throw(ArgumentError("rotation width must be positive"))
    dictionary = _dual_region_dictionary(A, P, J, L, U, learn)
    scale = max.(vec(sqrt.(sum(abs2, dictionary; dims=1))), floatmin(Float64))
    factor = svd(dictionary ./ transpose(scale); full=false)
    singular_values = Array(factor.S)
    keep = findall(>(first(singular_values) * 1e-10), singular_values)
    isempty(keep) && error("the augmented dictionary has no resolved directions")
    inverse = factor.V[:, keep] ./ (scale .* transpose(factor.S[keep]))
    h = factor.U[:, keep]' * _dual_region_phase(A[learn, :], P[rot.ids, :])
    background = h[:, 1:rot.nb]
    region = h[:, rot.nb+1:end]
    gram = ((1 - mass) / rot.nb) .* (background * background') +
        ((mass + 0.25) / rot.nr) .* (region * region')
    system = _dual_region_eigensystem(gram)
    width = min(cap, length(keep))
    return inverse * _dual_region_backend(A, system.vectors[:, end:-1:end-width+1])
end

"""Return global and ROI weighted RMS errors, with physical ROI mass `mass`."""
function _dual_region_prediction_error!(scratch, prediction, truth, panel, mass)
    nb, weights = panel.nb, panel.weights
    0 < nb < size(truth, 2) || throw(ArgumentError("both error strata must be nonempty"))
    length(weights) == size(truth, 1) || throw(DimensionMismatch("row weights"))
    squared = reshape(view(scratch, 1:length(truth)), size(truth))
    @. squared = abs2(prediction - truth)
    background = dot(weights, vec(sum(@view(squared[:, 1:nb]); dims=2))) / nb
    region = dot(weights, vec(sum(@view(squared[:, nb+1:end]); dims=2))) / (size(truth, 2) - nb)
    return [sqrt(max(0.0, (1 - mass) * background + mass * region)), sqrt(max(0.0, region))]
end

"""
    _dual_region_coefficient_map(q)

Return the adjoint of the calibration pseudoinverse, using the Dec4 relative
singular-value cutoff `1e-10`. Construct this map only after fixing a prefix;
prefixes with weak pivots require their own independently truncated SVD.
"""
function _dual_region_coefficient_map(q)
    factor = svd(ComplexF64.(q); full=false)
    values = Array(factor.S)
    isempty(values) && throw(ArgumentError("the calibration basis must be nonempty"))
    threshold = first(values) * 1e-10
    inverse = _dual_region_backend(q, [s > threshold ? inv(s) : 0.0 for s in values])
    return (factor.U .* transpose(inverse)) * factor.Vt
end

"""
    _dual_region_screen(A, P, qc, qval, cal, panels, mass, tol, limit)

Score nested calibration prefixes on independent development panels. A stable
unpivoted QR shares its projection and triangular solve across all prefixes;
otherwise each tested prefix gets an independently thresholded SVD. Refine the
first passing coarse interval in ascending order, since development errors need
not decrease with rank. Return `(choice, rank_table, ideal_errors)`. The weighted
full-width development projection is diagnostic only and is returned only when
calibration misses the `0.82tol` selection margin.
"""
function _dual_region_screen(A, P, qc, qval, cal, panels, mass, tol, limit)
    isempty(panels) && throw(ArgumentError("rank screening requires development panels"))
    length(qval) == length(panels) || throw(DimensionMismatch("development basis panels"))
    size(qc, 1) == length(cal) || throw(DimensionMismatch("calibration rows"))
    size(qc, 1) >= size(qc, 2) || throw(ArgumentError("calibration requires at least as many rows as basis columns"))
    rank_limit = min(limit, size(qc, 2))
    rank_limit > 0 || throw(ArgumentError("rank screening requires a positive prefix limit"))
    calibration_basis = ComplexF64.(qc)
    vectors, triangular = _dual_region_thin_qr(calibration_basis)
    diagonal = abs.(Array(diag(triangular)))
    stable = all(>(1e-9 * maximum(diagonal)), diagonal)
    truth = [_dual_region_phase(A[panel.rows, :], P[panel.voxels, :]) for panel in panels]
    calibration = map(panels) do panel
        h = _dual_region_phase(A[cal, :], P[panel.voxels, :])
        stable ? vectors' * h : h
    end
    predictions = [zero(h) for h in truth]
    fitted = stable ? [q / UpperTriangular(triangular) for q in qval] : nothing
    squared = similar(first(truth), Float64, maximum(length, truth))

    function score_prefix!(rank, modes, trial=nothing)
        coefficient_map = stable ? nothing : _dual_region_coefficient_map(@view calibration_basis[:, 1:rank])
        errors = map(eachindex(panels)) do i
            h = truth[i]
            dest = isnothing(trial) ? predictions[i] : reshape(view(trial, 1:length(h)), size(h))
            if stable
                # Keep the passing coarse prediction intact while testing shorter prefixes.
                isnothing(trial) || copyto!(dest, predictions[i])
                α = isnothing(trial) ? one(eltype(dest)) : -one(eltype(dest))
                @views mul!(dest, fitted[i][:, modes], calibration[i][modes, :], α, one(α))
            else
                @views mul!(dest, qval[i][:, 1:rank], coefficient_map' * calibration[i])
            end
            _dual_region_prediction_error!(squared, dest, h, panels[i], mass)
        end
        return (; rank, errors, worst=maximum(maximum, errors))
    end

    threshold = 0.82 * tol
    records = NamedTuple[]
    previous = 0
    ranks = sort!(unique(vcat(1, collect(4:4:rank_limit), rank_limit)))
    for rank in ranks
        result = score_prefix!(rank, previous+1:rank)
        push!(records, result)
        if result.worst < threshold
            passed = result
            trial = previous+1 < rank ? similar(squared, eltype(first(truth))) : nothing
            for reduced_rank in previous+1:rank-1
                test = score_prefix!(reduced_rank, reduced_rank+1:rank, trial)
                push!(records, test)
                if test.worst < threshold
                    passed = test
                    break
                end
            end
            return passed, sort!(records; by=result -> result.rank), nothing
        end
        previous = rank
    end

    # This ideal development-row projection distinguishes calibration error
    # from a limited frozen time subspace. It never replaces calibration.
    ideal = map(eachindex(panels)) do i
        root_weights = sqrt.(panels[i].weights)
        weighted_basis = qval[i] .* root_weights
        weighted_truth = truth[i] .* root_weights
        factor = svd(weighted_basis; full=false)
        values = Array(factor.S)
        keep = findall(>(first(values) * 1e-10), values)
        vectors = factor.U[:, keep]
        best = (vectors * (vectors' * weighted_truth)) ./ root_weights
        return _dual_region_prediction_error!(squared, best, truth[i], panels[i], mass)
    end
    return records[argmin([record.worst for record in records])], records, ideal
end
