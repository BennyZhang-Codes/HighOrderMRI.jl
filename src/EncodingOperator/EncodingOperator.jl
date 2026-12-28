import LinearOperatorCollection

abstract type HOOp{T} <: AbstractLinearOperator{T} end

# A finite diagonal can overflow when copied to a lower-precision operator.
# Check before computing a tolerance from its scale or caching it on a GPU.
function check_normal_weights(::Type{T}, weights) where T<:AbstractFloat
    all(w -> isfinite(w) && isfinite(T(real(w))) && isfinite(T(imag(w))), weights) ||
        throw(ArgumentError("normal weights must be finite in the operator precision $T"))
    return nothing
end

function standard_normal_operator(op, weights)
    T = eltype(LinearOperators.storage_type(op))
    diagonal = weights isa LinearOperatorCollection.WeightingOp ? weights.weights : weights
    diagonal isa AbstractVector && check_normal_weights(real(T), diagonal)
    return LinearOperatorCollection.NormalOp(T; parent=op, weights)
end

include("prep_kspha.jl")
include("gpu_workers.jl")
include("gpu_lifecycle.jl")

include("HighOrderExplicitOp.jl")
include("HighOrderLowRankOp.jl")
