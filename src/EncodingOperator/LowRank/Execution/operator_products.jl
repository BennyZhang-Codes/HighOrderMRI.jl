# -------------------------------------------------------------------------
# Fused Kernels
# -------------------------------------------------------------------------
# x_w already includes the conjugated spatial factor.
function kernel_scatter_csm!(grid_flat, x_w, csm, c, mask_idx, nVox)
    v = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if v <= nVox
        @inbounds idx = mask_idx[v]
        @inbounds grid_flat[idx] = x_w[v] * csm[v, c]
    end
    return nothing
end

function kernel_gather_csm!(x_l, img_flat, csm, c, mask_idx, nVox)
    v = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if v <= nVox
        @inbounds idx = mask_idx[v]
        @inbounds x_l[v] += img_flat[idx] * conj(csm[v, c])
    end
    return nothing
end


# -------------------------------------------------------------------------
# Forward and adjoint products
# -------------------------------------------------------------------------
function ensure_per_readout_cache!(op::HighOrderLowRankOp)
    if op.basis_layout === :per_readout && op.per_readout_storage in (:cpu, :regenerate)
        if op.readout_cache === nothing || op.readout_cache.released
            dims = lowrank_nfft_dims(op.grid_size)
            op.readout_cache = PerReadoutCache(op.basis, op.nfft_traj, dims;
                capacity=op.per_readout_cache_size, first_plan=op.nfftplan)
        end
    end
    return nothing
end

"""
    lowrank_product_block(op, cache, dyn)

Return `(rows, plan, basis, offset)` for one forward or adjoint block.

Mode `r` pairs `op.q[rows, r]` with `basis[:, offset + r]`. A shared
`nVox × R` basis uses all `nSam*nDyn` rows and zero offset. In the
per-readout layout, `dyn` selects `nSam` rows and `L` columns at offset
`(dyn - 1)*op.L` in the resident basis.

For streamed factors, `acquire_readout!` updates the NFFT nodes and selects
an `nVox × L` cache slot with zero offset. Call `finish_readout!` after
submitting the last kernel that reads the slot.
"""
function lowrank_product_block(
    op,
    cache,
    dyn,
    )
    if op.basis_layout === :shared
        return 1:(op.nSam * op.nDyn), op.nfftplan, op.basis, 0
    end
    rows = ((dyn - 1) * op.nSam + 1):(dyn * op.nSam)
    if cache === nothing
        return rows, op.readout_plans[dyn], op.basis, (dyn - 1) * op.L
    end
    slot = acquire_readout!(cache, dyn)
    return rows, first(cache.plans), cache.basis[slot], 0
end

"""
    prod!(y, op::HighOrderLowRankOp, x)

Write `A*x` into `y` and return `y`.

The image `x` covers the full grid or the `nVox` masked voxels. The signal
`y` has logical shape `(nSam, nDyn, nCha)`, with samples varying fastest.
Within each block, `F` is the `length(rows) × nVox` NFFT on the mask.
For coil `c` with sensitivity `C_c = op.csm[:, c]`, the signal is

    y_c = Σ_r q_r ⊙ F(x_masked ⊙ C_c ⊙ conj(s_r))

Here `⊙` denotes elementwise multiplication, `q_r = op.q[rows, r]` and
`s_r = basis[:, offset + r]`. The stored coefficients `op.q` include the
zeroth-order phase, optional NFFT center correction and `1/sqrt(nVox)` scale.
"""
function prod!(
    y  :: AbstractVector{Complex{T}},
    op :: HighOrderLowRankOp{T},
    x  :: AbstractVector{Complex{T}},
    ) where T
    # Rank and local-channel workers keep their own NFFT plans and workspaces.
    op.normal_backend.distribution === :rank && return rank_shared_forward!(y, op, x)
    local_channel_storage(op.normal_backend.options) && return channel_shared_forward!(y, op, x)
    ensure_per_readout_cache!(op)

    workspace  = op.workspace
    grid_flat  = workspace.grid_flat_prod
    k_signal   = workspace.k_signal
    x_weighted = workspace.x_weighted

    x_masked = length(x) == prod(op.grid_size) ? view(x, op.mask_idx) : x

    nPoint = op.nSam * op.nDyn
    y_global = reshape(y, nPoint, op.nCha)
    fill!(y_global, zero(Complex{T}))

    nfft_dims = lowrank_nfft_dims(op.grid_size)
    nfft_img  = reshape(grid_flat, nfft_dims)

    rank = size(op.q, 2)

    threads = 256
    blocks_vox = cld(op.nVox, threads)

    nBlocks = op.basis_layout === :per_readout ? op.nDyn : 1
    cache = op.readout_cache
    cache === nothing || prime_readout_cache!(cache)
    try
        for dyn in 1:nBlocks
            rows, plan, basis, offset = lowrank_product_block(op, cache, dyn)
            for r = 1:rank
                column = offset + r
                if basis isa PackedSpatialBasis
                    if x_weighted isa CuArray
                        @cuda threads=threads blocks=blocks_vox kernel_weight_spatial_basis!(
                            x_weighted, x_masked, basis, column, op.nVox)
                    else
                        @inbounds for v in 1:op.nVox
                            x_weighted[v] = x_masked[v] * conj(basis[v, column])
                        end
                    end
                else
                    @views @. x_weighted = x_masked * conj(basis[:, column])
                end
                for c = 1:op.nCha
                    if grid_flat isa CuArray
                        @cuda threads=threads blocks=blocks_vox kernel_scatter_csm!(
                            grid_flat, x_weighted, op.csm, c, op.mask_idx, op.nVox)
                    else
                        @views @. grid_flat[op.mask_idx] = x_weighted * op.csm[:, c]
                    end
                    mul!(k_signal, plan, nfft_img)
                    @views @. y_global[rows, c] += k_signal * op.q[rows, r]
                end
            end
            cache === nothing || finish_readout!(cache, dyn)
        end
    finally
        # Wait for pending transfers even on error. close(op) releases the cache.
        cache === nothing || drain_readout_copies!(cache)
    end

    return y
end

"""
    ctprod!(x, op::HighOrderLowRankOp, y)

Write the unweighted adjoint `Aᴴ*y` into `x` and return `x`.

Interpret `y` as `(nSam*nDyn, nCha)`. In the notation of `prod!`, each
block contributes

    x_masked += Σ_r s_r ⊙ (Σ_c conj(C_c) ⊙ Fᴴ(conj(q_r) ⊙ y_c))

`Fᴴ` restricts the adjoint NFFT to the mask. The output holds either
`nVox` values or the full grid with zeros outside the mask.
"""
function ctprod!(
    x  :: AbstractVector{Complex{T}},
    op :: HighOrderLowRankOp{T},
    y  :: AbstractVector{Complex{T}},
    ) where T
    op.normal_backend.distribution === :rank && return rank_shared_adjoint!(x, op, y)
    local_channel_storage(op.normal_backend.options) && return channel_shared_adjoint!(x, op, y)
    ensure_per_readout_cache!(op)

    # Full-grid CUDA adjoints can reuse active workers for shared or streamed
    # factors. The parent operator releases these workers in close(op).
    cached = op.normal_backend.operator
    if cached isa MultiGPUHighOrderNormalOp && !cached.state.released &&
       x isa CuArray && y isa CuArray && length(x) == prod(op.grid_size)
        if op.basis_layout === :shared
            return multi_gpu_highorder_adjoint!(x, cached.state, y)
        elseif op.per_readout_storage in (:cpu, :regenerate)
            return multi_gpu_highorder_adjoint!(x, cached.state, y, op.csm)
        end
    end

    nPoint = op.nSam * op.nDyn
    y_global = reshape(y, nPoint, op.nCha)

    workspace  = op.workspace
    grid_flat  = workspace.grid_flat_ctprod
    k_weighted = workspace.k_weighted
    x_masked   = workspace.x_masked
    x_l        = workspace.x_l

    fill!(x_masked, zero(Complex{T}))

    nfft_dims = lowrank_nfft_dims(op.grid_size)
    nfft_img  = reshape(grid_flat, nfft_dims)

    rank = size(op.q, 2)

    threads = 256
    blocks_vox = cld(op.nVox, threads)

    nBlocks = op.basis_layout === :per_readout ? op.nDyn : 1
    cache = op.readout_cache
    cache === nothing || prime_readout_cache!(cache)
    try
        for dyn in 1:nBlocks
            rows, plan, basis, offset = lowrank_product_block(op, cache, dyn)
            for r = 1:rank
                column = offset + r
                fill!(x_l, zero(Complex{T}))
                for c = 1:op.nCha
                    @views @. k_weighted = y_global[rows, c] * conj(op.q[rows, r])
                    mul!(nfft_img, adjoint(plan), k_weighted)
                    if grid_flat isa CuArray
                        @cuda threads=threads blocks=blocks_vox kernel_gather_csm!(
                            x_l, grid_flat, op.csm, c, op.mask_idx, op.nVox)
                    else
                        @views @. x_l += grid_flat[op.mask_idx] * conj(op.csm[:, c])
                    end
                end
                if basis isa PackedSpatialBasis
                    if x_masked isa CuArray
                        @cuda threads=threads blocks=blocks_vox kernel_accumulate_spatial_basis!(
                            x_masked, x_l, basis, column, op.nVox)
                    else
                        @inbounds for v in 1:op.nVox
                            x_masked[v] += x_l[v] * basis[v, column]
                        end
                    end
                else
                    @views @. x_masked += x_l * basis[:, column]
                end
            end
            cache === nothing || finish_readout!(cache, dyn)
        end
    finally
        cache === nothing || drain_readout_copies!(cache)
    end

    if length(x) == prod(op.grid_size)
        fill!(x, zero(Complex{T}))
        view(x, op.mask_idx) .= x_masked
    else
        x .= x_masked
    end

    return x
end

# -------------------------------------------------------------------------
# Adjoint Operator Definition
# -------------------------------------------------------------------------
Base.eltype(::HighOrderLowRankOp{T}) where T = Complex{T}

function Base.adjoint(op::HighOrderLowRankOp{T}) where T
    return LinearOperator{Complex{T}}(
                              op.ncol,
                              op.nrow,
                              op.symmetric,
                              op.hermitian,
                              (res, y) -> ctprod!(res, op, y),
                              nothing,
                              (res, x) -> prod!(res, op, x),
                              S=typeof(op.Mv))
  end

function Base.size(op::HighOrderLowRankOp)
    return (op.nSam * op.nCha * op.nDyn, prod(op.grid_size))
end

function Base.size(op::HighOrderLowRankOp, dim::Int)
    return dim == 1 ? op.nSam * op.nCha * op.nDyn : prod(op.grid_size)
end

import LinearAlgebra: mul!
function mul!(
    y  :: AbstractVector{Complex{T}},
    op :: HighOrderLowRankOp{T},
    x  :: AbstractVector{Complex{T}},
    ) where T
    prod!(y, op, x)
end

function mul!(
    y  :: AbstractVector{Complex{T}},
    op :: HighOrderLowRankOp{T},
    x  :: AbstractVector{Complex{T}},
    α,
    β,
    ) where T
    if iszero(β)
        prod!(y, op, x)
        α == one(α) || (@. y = α * y)
    else
        y_tmp = similar(y)
        prod!(y_tmp, op, x)
        @. y = α * y_tmp + β * y
    end

    return y
end

function Base.:*(op::HighOrderLowRankOp{T}, x::AbstractVector{Complex{T}}) where T
    y = fill!(similar(op.q, Complex{T}, op.nSam * op.nCha * op.nDyn), 0)
    mul!(y, op, x)
    return y
end
