_dual_region_backend(::AbstractArray, values) = Array(values)
_dual_region_backend(::CuArray, values) = CuArray(values)
_dual_region_host(a) = Array(a)

"""
    lowrank_phase(a, p)

Evaluate the residual modulation `H = cis.(2π .* (a * transpose(p)))`
in double precision. For `nRow` ADC samples and `nSite` voxels, the two
feature matrices have sizes `(nRow, d)` and `(nSite, d)`. The result is an
`nRow × nSite` complex matrix on the same backend.
"""
function lowrank_phase(a::AbstractMatrix, p::AbstractMatrix)
    size(a, 2) == size(p, 2) || throw(DimensionMismatch("Phase feature dimensions differ"))
    θ = (2π) .* (Float64.(a) * transpose(Float64.(p)))
    return complex.(cos.(θ), sin.(θ))
end

"""
    phase_prediction_error!(scratch, prediction, truth, panel, mass)

Compare two `nRow × nSite` modulation matrices. Write the squared complex
differences into the first `length(truth)` entries of `scratch`.

Let `b` and `r` be the mean squared errors over the first `panel.nb`
background columns and the remaining ROI columns, respectively. Weight
the ADC rows by `panel.weights`. Return the mask and ROI errors

    [sqrt((1 - mass)*b + mass*r), sqrt(r)]

Here `mass` is the fraction of mask voxels in the ROI, independent of
the fitting weight. The exact modulation has unit magnitude.
"""
function phase_prediction_error!(
    scratch,
    prediction,
    truth,
    panel,
    mass,
    )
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
    phase_panel_error(A, P, deployed, panel, mass; chunk_size)

Evaluate `Q[rows, :] * S[sites, :]'` against the physical phase in blocks
of at most `chunk_size` ADC rows. Read `S` through `deployed.spatial_block`
so the error includes any quantization of the stored factors.

Return the sampled relative RMS errors `(mask, roi)` using the same
strata and row weights as `phase_prediction_error!`.
"""
function phase_panel_error(
    A,
    P,
    deployed,
    panel,
    mass;
    chunk_size,
    )
    rows, sites, nb, weights = panel
    nr = length(sites)-nb
    nb > 0 && nr > 0 || throw(ArgumentError("each dual-region panel requires background and ROI voxels"))
    s = ComplexF64.(_dual_region_backend(A, deployed.spatial_block(sites)))
    size(s) == (length(sites), size(deployed.q, 2)) || throw(DimensionMismatch("deployed spatial audit block"))
    background, roi = 0.0, 0.0
    host_weights = Float64.(_dual_region_host(weights))
    for first in 1:chunk_size:length(rows)
        at = first:min(first+chunk_size-1, length(rows))
        t = rows[at]
        q = ComplexF64.(_dual_region_backend(A, deployed.q[t, :]))
        residual = q * adjoint(s) - lowrank_phase(A[t, :], P[sites, :])
        bg_mse = vec(_dual_region_host(sum(abs2, @view(residual[:, 1:nb]); dims=2)))
        roi_mse = vec(_dual_region_host(sum(abs2, @view(residual[:, nb+1:end]); dims=2)))
        background += dot(host_weights[at], bg_mse) / nb
        roi += dot(host_weights[at], roi_mse) / nr
    end
    global_error, roi_error = sqrt((1-mass)*background+mass*roi), sqrt(roi)
    all(isfinite, (global_error, roi_error)) || error("Nonfinite dual-region deployed residual")
    return (mask=global_error, roi=roi_error)
end

# Existing phase diagnostics also call these internal names directly.
const _dual_region_phase = lowrank_phase
const _dual_region_panel_error = phase_panel_error
const _dual_region_prediction_error! = phase_prediction_error!
