const _WEIGHTED_CUR_SVD_RTOL = 1e-10

"""Factor the FP64 weighted phase intersection and find its resolved rank."""
function _weighted_cur_cross_svd(H::AbstractMatrix, wt, wv)
    m, n = size(H)
    min(m, n) > 0 || throw(ArgumentError("The weighted CUR cross must be nonempty"))
    a = sqrt.(_weighted_cur_host_weights(wt, m, "Time weights"))
    b = sqrt.(_weighted_cur_host_weights(wv, n, "Space weights"))
    x = a .* ComplexF64.(Array(H)) .* transpose(b)
    all(isfinite, x) || throw(ArgumentError("The weighted CUR cross must be finite"))
    factor = svd!(x; full=false)
    σ = factor.S
    resolved_rank = count(>(first(σ)*_WEIGHTED_CUR_SVD_RTOL), σ)
    return (; factor, resolved_rank, root_wv=b)
end

"""Return the original weighted CUR time map for a resolved rank prefix."""
function _weighted_cur_time_map(cross, rank::Integer)
    0 < rank <= cross.resolved_rank ||
        throw(ArgumentError("Weighted CUR rank $rank exceeds the resolved cross rank $(cross.resolved_rank)"))
    r = 1:rank
    return (cross.root_wv .* cross.factor.V[:, r]) .* transpose(inv.(cross.factor.S[r]))
end

"""
    _weighted_cur_fit_map(qcal, weights)

Refit the space coefficients to the actual ComplexF32 calibration rows of Q.
Return the M × R adjoint of the weighted pseudoinverse map, for projection
against the negative-phase spatial matrix. A rank-deficient fit has
`map=nothing` and carries its singular-value diagnostics.
"""
function _weighted_cur_fit_map(qcal::AbstractMatrix{ComplexF32}, weights)
    m, r = size(qcal)
    min(m, r) > 0 || throw(ArgumentError("The weighted CUR calibration must be nonempty"))
    a = sqrt.(_weighted_cur_host_weights(weights, m, "Calibration weights"))
    b = a .* ComplexF64.(Array(qcal))
    all(isfinite, b) || throw(ArgumentError("The weighted CUR calibration must be finite"))
    factor = svd!(b; full=false)
    σ = factor.S
    k = count(>(first(σ)*_WEIGHTED_CUR_SVD_RTOL), σ)
    info = (; min_singular=last(σ), max_singular=first(σ), numerical_rank=k,
        condition=k == r ? first(σ)/last(σ) : Inf, pinv_norm=k == 0 ? Inf : inv(σ[k]))
    k == r || return (; map=nothing, info)
    # The multiplication and division order is that of the original F0.
    co = ((a .* factor.U) ./ transpose(σ)) * factor.Vt
    all(isfinite, co) || throw(ArgumentError("The weighted CUR recovery map must be finite"))
    return (; map=co, info)
end
