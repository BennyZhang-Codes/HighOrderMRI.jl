mutable struct SharedSpatialBasis{T, BM<:AbstractMatrix{Complex{T}}, CA<:AbstractArray{Complex{T},3}}
    basis      :: BM         # [nVox, max_rank]
    coeff      :: CA         # [max_rank, L, nDyn]
    rank       :: Int        # shared rank
    max_rank   :: Int
    tol        :: T
    errors     :: Vector{T}  # additional compression error for each dynamic
end

"""
    global_recompress_shared_basis(q, basis, tol)

Apply a final, optional compression to an already shared representation
`q * basis'`.  The incremental shared-basis construction maintains orthonormal
columns in `basis`; consequently the eigenvalues of `q' * q` are the squared
singular values of that representation.  Keeping the leading eigenvectors
`Z` gives `q_new = q * Z`, `basis_new = basis * Z`.

The returned `relative_error` is the Frobenius-norm error introduced relative
to the input representation.  It deliberately excludes local rSVD and online
shared-basis errors.

Optional keywords `rank`, `weights` and `coil_weights` select the generalized
compression. Its blocked ComplexF64 Grams account for nonorthogonal spatial
factors. `weights` and `coil_weights` are real, nonnegative metric diagonals
with positive total weight, not square roots; the reported tail then uses
that weighted norm. A full-rank rotation preserves the input representation
up to rounding. The original three-argument call retains the original path.
"""
function global_recompress_shared_basis(
    q::AbstractMatrix{Complex{T}},
    basis::AbstractMatrix{Complex{T}},
    tol::T;
    rank::Union{Nothing,Int}=nothing,
    weights=nothing,
    coil_weights=nothing,
    chunk_size::Int=32768,
) where {T<:AbstractFloat}
    if rank !== nothing || weights !== nothing || coil_weights !== nothing
        return weighted_recompress_shared_basis(q, basis, tol;
            rank, weights, coil_weights, chunk_size)
    end
    tol >= zero(T) || throw(ArgumentError("global basis tolerance must be non-negative"))
    size(q, 2) == size(basis, 2) || throw(DimensionMismatch("q and basis must have the same rank"))

    pre_rank = size(q, 2)
    pre_rank == 0 && return q, basis, (
        pre_rank=0, rank=0, relative_error=zero(T), basis_orthogonality_error=zero(T),
    )

    # This is intentionally a host-side R×R eigendecomposition.  Form the two
    # Grams on the selected array first, so CUDA setup transfers only R² values
    # rather than the potentially multi-gigabyte q and spatial-basis matrices.
    # R is bounded by shared_rank_max, giving identical rank decisions on CPU
    # and CUDA paths.
    q_gram = similar(q, Complex{T}, pre_rank, pre_rank)
    mul!(q_gram, adjoint(q), q)
    gram = Matrix(q_gram)
    eig = eigen(Hermitian(gram))
    order = sortperm(real.(eig.values); rev=true)
    values = max.(T.(real.(eig.values[order])), zero(T))
    vectors = Matrix{Complex{T}}(eig.vectors[:, order])
    total_energy = sum(values)

    keep_rank = pre_rank
    relative_error = zero(T)
    if total_energy > eps(T)
        allowed_energy = tol^2 * total_energy
        discarded_energy = total_energy
        keep_rank = 0
        while keep_rank < pre_rank && discarded_energy > allowed_energy
            keep_rank += 1
            discarded_energy -= values[keep_rank]
        end
        # A zero rank is not useful to the NFFT operator even for a numerically
        # zero factor, so retain one direction in that degenerate case.
        keep_rank = max(keep_rank, 1)
        relative_error = sqrt(max(discarded_energy, zero(T)) / total_energy)
    end

    basis_gram = similar(basis, Complex{T}, pre_rank, pre_rank)
    mul!(basis_gram, adjoint(basis), basis)
    identity_gram = Matrix{Complex{T}}(I, pre_rank, pre_rank)
    basis_orthogonality_error = T(opnorm(Matrix(basis_gram) - identity_gram, Inf))

    if keep_rank == pre_rank
        return q, basis, (
            pre_rank=pre_rank, rank=keep_rank, relative_error=relative_error,
            basis_orthogonality_error=basis_orthogonality_error,
        )
    end

    z_host = @view vectors[:, 1:keep_rank]
    z = similar(q, Complex{T}, pre_rank, keep_rank)
    # The eigensystem is intentionally computed on the host.  Upload this
    # small rotation explicitly for CUDA arrays: generic copyto! otherwise
    # selects scalar host indexing on CuArray.
    if q isa CuArray
        copyto!(z, CuArray(z_host))
    else
        copyto!(z, z_host)
    end
    q_new = similar(q, Complex{T}, size(q, 1), keep_rank)
    basis_new = similar(basis, Complex{T}, size(basis, 1), keep_rank)
    mul!(q_new, q, z)
    mul!(basis_new, basis, z)

    return q_new, basis_new, (
        pre_rank=pre_rank, rank=keep_rank, relative_error=relative_error,
        basis_orthogonality_error=basis_orthogonality_error,
    )
end


function shared_factor_gram(factor, weights; chunk_size=32768)
    chunk_size > 0 || throw(ArgumentError("chunk_size must be positive"))
    gram = zeros(ComplexF64, size(factor, 2), size(factor, 2))
    for first in 1:chunk_size:size(factor, 1)
        rows = first:min(first+chunk_size-1, size(factor, 1))
        block = ComplexF64.(@view factor[rows, :])
        weighted = if weights === nothing
            block
        else
            values = reshape(weights[rows], :, 1)
            block .* (block isa CuArray ? CuArray(values) : values)
        end
        gram .+= Matrix(adjoint(block) * weighted)
        if block isa CuArray
            weighted === block || CUDA.unsafe_free!(weighted)
            CUDA.unsafe_free!(block)
        end
    end
    return Hermitian(gram)
end


function normalized_shared_weights(weights, count, name)
    weights === nothing && return nothing
    length(weights) == count || throw(DimensionMismatch("$name must have length $count"))
    eltype(weights) <: Real || throw(ArgumentError("$name must be real nonnegative metric weights"))
    values = Float64.(vec(Array(weights)))
    all(isfinite, values) && minimum(values) >= 0 && sum(values) > 0 ||
        throw(ArgumentError("$name must be finite, nonnegative and have positive total weight"))
    values ./= sum(values)/count
    return values
end


function shared_coil_weights(csm)
    weights = zeros(Float64, size(csm, 1))
    for c in axes(csm, 2)
        @inbounds @simd for v in axes(csm, 1)
            weights[v] += abs2(ComplexF64(csm[v, c]))
        end
    end
    return weights
end


function weighted_recompress_shared_basis(q::AbstractMatrix{Complex{T}},
    basis::AbstractMatrix{Complex{T}}, tol::T;
    rank=nothing, weights=nothing, coil_weights=nothing, chunk_size=32768,
) where {T<:AbstractFloat}
    tol >= zero(T) || throw(ArgumentError("global basis tolerance must be non-negative"))
    pre_rank = size(q, 2)
    pre_rank == size(basis, 2) && pre_rank > 0 ||
        throw(DimensionMismatch("q and basis must have the same positive rank"))
    rank === nothing || 1 <= rank <= pre_rank ||
        throw(ArgumentError("global_basis_rank must lie in 1:$pre_rank"))
    dw = normalized_shared_weights(weights, size(q, 1), "global_basis_weights")
    cw = normalized_shared_weights(coil_weights, size(basis, 1), "coil weights")
    gq = shared_factor_gram(q, dw; chunk_size)
    gb = shared_factor_gram(basis, cw; chunk_size)
    F = eigen(gb)
    minimum(F.values) > maximum(F.values) * 1e-12 ||
        throw(ArgumentError("spatial factors are rank deficient in the compression metric"))
    root = F.vectors * Diagonal(sqrt.(F.values)) * F.vectors'
    inverse = F.vectors * Diagonal(inv.(sqrt.(F.values))) * F.vectors'
    spectrum = eigen(Hermitian(root * gq * root))
    order = sortperm(spectrum.values; rev=true)
    values = max.(spectrum.values[order], 0)
    total = sum(values)
    keep = if rank === nothing
        tail = total
        count = 0
        while count < pre_rank && tail > Float64(tol)^2 * total
            count += 1
            tail = sum(@view values[count+1:end])
        end
        max(1, count)
    else
        rank
    end
    z = spectrum.vectors[:, order[1:keep]]
    qmap = Complex{T}.(root * z)
    bmap = Complex{T}.(inverse * z)
    q_new = q * (q isa CuArray ? CuArray(qmap) : qmap)
    basis_new = basis * (basis isa CuArray ? CuArray(bmap) : bmap)
    unweighted = cw === nothing ? gb : shared_factor_gram(basis, nothing; chunk_size)
    error = total > 0 ? sqrt(sum(@view(values[keep+1:end]))/total) : 0.0
    return q_new, basis_new, (pre_rank, rank=keep, relative_error=T(error),
        basis_orthogonality_error=T(opnorm(unweighted-I, Inf)),
        weighted=dw !== nothing || cw !== nothing, gram_precision=Float64)
end

function SharedSpatialBasis(
    prototype,
    ::Type{T},
    nVox    :: Int,
    L       :: Int,
    nDyn    :: Int,
    max_rank:: Int,
    tol     :: T,
) where T<:AbstractFloat

    @assert max_rank > 0
    @assert max_rank <= nVox
    @assert tol >= zero(T)

    basis = similar(prototype, Complex{T}, nVox, max_rank)
    coeff = similar(prototype, Complex{T}, max_rank, L, nDyn)

    fill!(basis, zero(Complex{T}))
    fill!(coeff, zero(Complex{T}))

    return SharedSpatialBasis(basis, coeff, 0, max_rank, tol, zeros(T, nDyn))
end

mutable struct SharedBasisUpdateWorkspace{CM<:AbstractMatrix, CM64<:AbstractMatrix}
    v_scaled  :: CM  # [nVox, L]
    residual  :: CM  # [nVox, L]
    residual64:: CM64
    correction:: CM  # [max_rank, L]
    gram      :: CM64 # [L, L]
    transform :: CM  # [L, L]
end

function SharedBasisUpdateWorkspace(
    prototype,
    ::Type{T},
    nVox   :: Int,
    L      :: Int,
    max_rank:: Int,
) where T<:AbstractFloat

    residual = similar(prototype, Complex{T}, nVox, L)
    residual64 = T === Float64 ? residual : similar(prototype, ComplexF64, nVox, L)

    return SharedBasisUpdateWorkspace(
        similar(prototype, Complex{T}, nVox, L),
        residual,
        residual64,
        similar(prototype, Complex{T}, max_rank, L),
        similar(prototype, ComplexF64, L, L),
        similar(prototype, Complex{T}, L, L),
    )
end


function update_shared_basis!(
    shared      :: SharedSpatialBasis{T},
    workspace   :: SharedBasisUpdateWorkspace,
    v_scaled    :: AbstractMatrix{Complex{T}},
    dyn         :: Int,
    total_energy:: T,
) where T<:AbstractFloat

    @assert size(v_scaled, 1) == size(shared.basis, 1)
    @assert size(v_scaled, 2) == size(shared.coeff, 2)
    @assert 1 <= dyn <= size(shared.coeff, 3)

    r = shared.rank
    L = size(v_scaled, 2)

    residual = workspace.residual
    copyto!(residual, v_scaled)

    # 当前dynamic的系数先清零
    fill!(@view(shared.coeff[:, :, dyn]), zero(Complex{T}))

    # ---------------------------------------------------------
    # 第一次投影：C = BᴴV, R = V - BC
    # ---------------------------------------------------------
    if r > 0
        B = @view shared.basis[:, 1:r]
        C = @view shared.coeff[1:r, :, dyn]

        mul!(C, adjoint(B), v_scaled)
        mul!(residual, B, C, -one(Complex{T}), one(Complex{T}))

        # -----------------------------------------------------
        # 第二次正交化，减少累计数值误差
        # -----------------------------------------------------
        correction = @view workspace.correction[1:r, :]

        mul!(correction, adjoint(B), residual)
        C .+= correction

        mul!(residual, B, correction, -one(Complex{T}), one(Complex{T}))
    end

    if total_energy <= eps(T)
        shared.errors[dyn] = zero(T)
        return zero(T), 0
    end

    # ---------------------------------------------------------
    # G = RᴴR，only L×L
    # ---------------------------------------------------------
    gram = workspace.gram
    if T !== Float64
        workspace.residual64 .= residual
    end
    mul!(gram, adjoint(workspace.residual64), workspace.residual64)

    # L is small
    gram_cpu = Array(gram)
    eig = eigen(Hermitian(gram_cpu))

    order = sortperm(real.(eig.values); rev=true)
    values = max.(real.(eig.values[order]), 0.0)
    vectors = eig.vectors[:, order]

    if !isempty(values)
        numerical_threshold = eps(Float64) * max(maximum(values), 1.0)
        values[values .< numerical_threshold] .= 0.0
    end

    allowed_energy = Float64(shared.tol)^2 * Float64(total_energy)
    remaining_energy = sum(values)
    n_add = 0

    while n_add < L && remaining_energy > allowed_energy
        n_add += 1
        remaining_energy = n_add == L ? 0.0 : sum(@view values[(n_add + 1):L])
    end

    relative_error = T(sqrt(max(remaining_energy, 0.0) / total_energy))

    if n_add == 0
        shared.errors[dyn] = relative_error
        return relative_error, 0
    end

    if r + n_add > shared.max_rank
        required_rank = r + n_add

        error(
            "Shared spatial basis rank limit exceeded: " *
            "dynamic=$dyn, current_rank=$r, " *
            "required_rank=$required_rank, " *
            "max_rank=$(shared.max_rank), " *
            "estimated_relative_error=$relative_error"
        )
    end

    # ---------------------------------------------------------
    # Qnew = residual * W * diag(1 / sqrt(λ))
    # ---------------------------------------------------------
    selected_values = values[1:n_add]

    if any(selected_values .<= 0.0)
        error(
            "Cannot normalize shared basis residual at dynamic=$dyn: " *
            "non-positive residual eigenvalue detected"
        )
    end

    transform_cpu = Complex{T}.(vectors[:, 1:n_add] .* reshape(inv.(sqrt.(selected_values)), 1, :))

    transform = @view workspace.transform[:, 1:n_add]
    copyto!(transform, transform_cpu)

    new_rows = (r + 1):(r + n_add)
    B_new = @view shared.basis[:, new_rows]

    mul!(B_new, residual, transform)

    C_new = @view shared.coeff[new_rows, :, dyn]
    mul!(C_new, adjoint(B_new), v_scaled)

    shared.rank += n_add
    shared.errors[dyn] = relative_error

    return relative_error, n_add
end


function reconstruct_spatial_factors!(
    destination::AbstractMatrix{Complex{T}},
    shared    :: SharedSpatialBasis{T},
    dyn       :: Int,
) where T<:AbstractFloat

    r = shared.rank

    if r == 0
        fill!(destination, zero(Complex{T}))
        return destination
    end

    B = @view shared.basis[:, 1:r]
    C = @view shared.coeff[1:r, :, dyn]

    mul!(destination, B, C)

    return destination
end

"""
    shared_temporal_basis(u, coeff, rank)

Stack the temporal factors of all readouts into `q` of size `(nSam*nDyn, rank)`.

For each readout, `U = u[:, :, dyn]` is `nSam × L_rank` and
`C = coeff[1:rank, :, dyn]` is `rank × L_rank`. Since `VΣ ≈ basis * C`,
the corresponding rows of `q` are `U * C'` and `E ≈ q * basis'`.
"""
function shared_temporal_basis(
    u,
    coeff,
    rank,
    )
    nSam, _, nDyn = size(u)
    q = similar(u, nSam * nDyn, rank)
    # Keep the output of mul! contiguous on both CPU and GPU.
    q_dyn = similar(u, nSam, rank)
    for dyn in 1:nDyn
        rows = ((dyn - 1) * nSam + 1):(dyn * nSam)
        U_dyn = @view u[:, :, dyn]
        C_dyn = @view coeff[1:rank, :, dyn]
        mul!(q_dyn, U_dyn, adjoint(C_dyn))
        @views q[rows, :] .= q_dyn
    end
    return q
end

"""
    incremental_shared_basis(times_host, fieldmap_host, bf_err_host,
                             kspha_err_host; arrayType, L_rank, kwargs...)

Build a shared spatial basis one readout at a time on the CPU or a single GPU.
Readouts index the last dimension of `times_host` (`nSam × nDyn`) and
`kspha_err_host` (`nErr × nSam × nDyn`). They share `fieldmap_host`
(`nVox` values) and `bf_err_host` (`nVox × nErr`).

Project each readout's `VΣ` onto the current basis. Use the eigenvalues of
the `L_rank × L_rank` residual Gram matrix `R' * R` to add directions until
the discarded energy is at most `shared_basis_tol^2 * sum(abs2, VΣ)`.

Return `(q, basis, rank, errors)`. The factors `q` and `basis` have sizes
`(nSam*nDyn, rank)` and `(nVox, rank)` and use `arrayType` for storage.
The host vector `errors` gives the relative Frobenius error of each basis
update, excluding rSVD truncation.
"""
function incremental_shared_basis(
    times_host :: Matrix{T},
    fieldmap_host,
    bf_err_host,
    kspha_err_host;
    arrayType,
    L_rank,
    rsvd_seed,
    rsvd_chunk,
    rsvd_oversample,
    rsvd_finalize,
    rsvd_backend,
    effective_shared_rank_max,
    shared_basis_tol,
    verbose,
    ) where T
    nSam, nDyn = size(times_host)
    nVox = length(fieldmap_host)
    L_total = L_rank + rsvd_oversample
    times_device = arrayType(times_host)
    fieldmap_device = arrayType(fieldmap_host)
    bf_err_device = arrayType(bf_err_host)
    kspha_err_device = arrayType(kspha_err_host)

    u = arrayType(zeros(Complex{T}, nSam, L_rank, nDyn))

    shared = SharedSpatialBasis(u, T, nVox, L_rank, nDyn, effective_shared_rank_max, shared_basis_tol)
    shared_workspace = SharedBasisUpdateWorkspace(u, T, nVox, L_rank, effective_shared_rank_max)
    rsvd_workspace = RSVDWorkspace(u, T, nSam, nVox, L_total, rsvd_chunk)

    for dyn = 1:nDyn
        times_dyn = times_device[:, dyn]
        kspha_err_dyn = kspha_err_device[:, :, dyn]

        v_scaled = shared_workspace.v_scaled
        u_trunc, total_energy = readout_rsvd!(v_scaled, times_dyn, fieldmap_device, bf_err_device,
            kspha_err_dyn, rsvd_chunk, rsvd_workspace; seed=rsvd_seed + dyn - 1,
            p_oversample=rsvd_oversample, rsvd_finalize, rsvd_backend, verbose)
        @views u[:, :, dyn] .= u_trunc
        relative_error, n_added = update_shared_basis!(shared, shared_workspace, v_scaled, dyn, total_energy)
        if verbose @info("Shared spatial basis update", dyn=dyn, added=n_added, rank=shared.rank, relative_error=relative_error) end
    end

    shared_rank = shared.rank
    shared_errors = copy(shared.errors)
    q = shared_temporal_basis(u, shared.coeff, shared_rank)
    basis = copy(@view shared.basis[:, 1:shared_rank])
    return q, basis, shared_rank, shared_errors
end
