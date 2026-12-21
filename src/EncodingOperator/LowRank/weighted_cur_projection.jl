"""
    _weighted_cur_full_q(A, Pj, L; gpus, chunk_size, memory_budget_bytes, ...)

Generate `ComplexF32.(phase(A, Pj) * L)` in the original ADC order with
bounded FP64 phase and projection tiles. The dense host output is shared by
the calibration fit and the standard and rank-distributed execution paths.
"""
function _weighted_cur_full_q(A::AbstractMatrix, Pj::AbstractMatrix, L::AbstractMatrix;
    gpus::AbstractVector{<:Integer}=Int[], chunk_size::Int=4096,
    memory_budget_bytes::Int=typemax(Int), memory_fraction::Real=0.7,
    device_memory_bytes=nothing, check_budget=nothing,
)
    size(A, 2) == size(Pj, 2) && size(Pj, 1) == size(L, 1) ||
        throw(DimensionMismatch("Weighted CUR temporal projection dimensions"))
    size(A, 1) > 0 && size(Pj, 1) > 0 && size(L, 2) > 0 ||
        throw(ArgumentError("Weighted CUR temporal projection requires samples, a dictionary and rank"))
    isnothing(check_budget) || check_budget()
    dictionary_bytes = 8BigInt(length(Pj))
    dictionary_bytes < memory_budget_bytes ||
        throw(DualRegionProjectionBudgetError("Weighted CUR temporal dictionary exceeds the host byte budget"))
    # The shared projector applies a negative phase. Negating the small
    # calibration dictionary makes it evaluate the positive temporal phase.
    negative_dictionary = .-Float64.(Pj)
    result = _dual_region_parallel_spatial(A, negative_dictionary, L;
        gpus, storage=:dense, assembly=:host, chunk_size, memory_fraction,
        memory_budget_bytes=memory_budget_bytes-Int(dictionary_bytes), device_memory_bytes,
        check_budget, reuse_dense_workspace=true)
    diagnostics = merge(result.diagnostics, (;
        host_peak_estimate=result.diagnostics.host_peak_estimate+Int(dictionary_bytes),
        dictionary_bytes=Int(dictionary_bytes), phase_entries=BigInt(size(A, 1))*size(Pj, 1)))
    return (; q=result.S, diagnostics)
end
