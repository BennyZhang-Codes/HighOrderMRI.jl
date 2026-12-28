# The right-hand side is supported on the mask. Starting at zero, both
# AᴴWᴴWA and scalar λI preserve this subspace. CGNR also limits iterations
# to the column count, so keep the full grid if that limit could change.
function use_masked_rank_cgnr(params, nvox, x0=get(params, :x0, 0))
    reg = params[:reg]
    return reg isa L2Regularization{<:Real} && isfinite(reg.λ) && reg.λ >= 0 &&
        x0 isa Number && iszero(x0) && params[:iterations] <= nvox
end

function masked_rank_normal(op::HighOrderLowRankOp, weights2)
    op.normal_backend.distribution === :rank && haskey(op.normal_backend.options, :schedule) ||
        throw(ArgumentError("masked CG requires a scheduled rank backend"))
    # Only this fresh view has masked dimensions. The worker state, public
    # operator and any existing normal views retain their full grid sizes.
    normal = normalOperator(op, weights2)
    normal.nrow = normal.ncol = op.nVox
    return normal
end

function masked_rank_rhs(op::HighOrderLowRankOp{T}, data; weighted_rhs=true) where {T}
    CUDA.device!(op.normal_backend.primary_gpu)
    rhs = CuVector{Complex{T}}(undef, op.nVox)
    return rank_shared_adjoint!(rhs, op, data; weighted_rhs)
end

function expand_rank_image(op::HighOrderLowRankOp, x)
    image = zeros(eltype(x), size(op, 2))
    image[op.mask_idx] = Array(x)
    return image
end


"""
    cgnr_from_image(E, normal, data, x0, params)

Solve for the correction to a nonzero initial image. With `E = W*A` and
`data = W*y`, the initial residual is `Eᴴ*data - (Eᴴ*E + λI)*x0`.
CGNR adds the same scalar L2 term when applying the normal to a direction.
"""
function cgnr_from_image(E, normal, data, x0, params)
    reg = params[:reg]
    params[:normalizeReg] isa NoNormalization && reg isa L2Regularization{<:Real} &&
        isfinite(reg.λ) && reg.λ >= 0 ||
        throw(ArgumentError("nonzero CGNR starts require NoNormalization() and a finite nonnegative scalar L2 weight"))

    x = similar(data, size(E, 2))
    if x0 isa Number
        fill!(x, x0)
    else
        copyto!(x, vec(x0))
    end
    all(isfinite, x) || throw(ArgumentError("x0 must be finite in the reconstruction precision"))
    iszero(params[:iterations]) && return x

    rhs = adjoint(E) * data
    rhs .-= normal * x
    rhs .-= reg.λ .* x
    iszero(rhs) && return x

    solver = createLinearSolver(CGNR; AHA=normal, params...)
    x .+= solve!(solver, rhs)
    return x
end


"""
    recon_HOOp(HOOp::HOOp{Complex{T}},
        Data::AbstractArray{Complex{T}, 2},
        weight::AbstractVector{Complex{T}},
        recParams::Dict;
        release_backend::Bool = true,
        encoding_weights::Union{Nothing,AbstractVector} = nothing) where T <: AbstractFloat

Reconstruct an image with a high-order encoding operator.

`Data` has one row per sample/dynamic point and one column per receive coil.
For dynamic low-rank encoding, reshape `(nSam, nDyn, nCha)` data to
`(nSam * nDyn, nCha)` without permuting axes. `weight` contains one raw
complex sample weight per row, repeated identically for all coils. Match the
floating-point precision of the operator, data, and weights.

The wrapper weights both the data and encoding operator: with `A = HOOp`
and diagonal `W` formed from the repeated raw weights, it passes `W * A` and
`W * vec(Data)` to the solver. The data normal is `Aᴴ Wᴴ W A`, so a raw
weight contributes `abs2(weight)` to the normal. Do not square the weights
before passing them here. [`samplingDensity`](@ref) already returns
square-root density weights for this convention.

`encoding_weights` optionally supplies one additional real or complex row
factor of precision `T`, on the same backend as `weight`. It modifies the
encoding, not the measured data: the solver receives
`diag(weight .* encoding_weights) * HOOp` and `diag(weight) * vec(Data)`.
The default `nothing` preserves the point-voxel model. For a finite box
voxel, use `HighOrderMRI.voxel_aperture` with the same prepared first-order
trajectory as the operator. Do not multiply the data by that aperture.

`recParams` must explicitly contain `:solver`, `:reg`, and `:reconSize`.
Remaining solver settings are merged with MRIReco's `defaultRecoParams()`;
select a solver and regularizer that are compatible. The returned image is
a CPU `Array` reshaped to `recParams[:reconSize]`.

CGNR starts at zero by default. With `NoNormalization()` and scalar L2
regularization, `recParams[:x0]` can be a full image or a flattened vector.
Scheduled rank execution and the local-channel CPU data path require a zero start.

For CUDA low-rank reconstruction and resident explicit backends, pass data
and weights as CUDA arrays on the primary GPU to match the solver's CUDA
storage. With `channel_storage=:local` or a pruned rank schedule,
CGNR with `NoNormalization()` also accepts a CPU data matrix and raw weights.
Workers form the weighted right-hand side using the normal operator's
`abs2(weight)` on each sample. Scheduled rank workers use the same host
weight calculation for CPU and CUDA inputs and require a zero start. With scalar
L2 regularization, scheduled rank CGNR works on masked voxels when the
iteration limit fits the mask. The returned image is zero outside the mask.

For `HighOrderLowRankOp`, workers normally start on the first normal
request. Local channel and rank execution can also start on a forward or
adjoint request. Fixed-rank Packed24 W-CUR can prepare scheduled rank
workers during construction. The wrapper releases the owned backend in a
`finally` block, including when reconstruction throws an exception.

Set `release_backend=false` to retain that backend for another reconstruction
with the same operator and weights. Call `close(HOOp)` after its final use.
Backend release retains the parent's factor arrays and per-readout source
queue; `close(HOOp)` also releases that queue. Later use of the parent can
recreate these resources lazily. To change normal weights while retaining
a distributed parent or batched `:single` operator, release the old backend
first and obtain a fresh normal view. Standard `:single` has no owned backend.

`release_backend` applies to distributed LowRank and batched `:single`
execution. Call `close(HOOp)` separately after the final use of a
resident Explicit operator.

See [Reconstruction workflow](/guide/reconstruction) for solver configuration
and [Multi-GPU execution](/guide/multi-gpu) for execution strategies and cleanup.
"""
function recon_HOOp(
    HOOp      :: HOOp{Complex{T}},
    Data      :: AbstractArray{Complex{T},2},
    weight    :: AbstractVector{Complex{T}},
    recParams :: Dict;
    release_backend :: Bool = true,
    encoding_weights :: Union{Nothing,AbstractVector} = nothing,
) where T<:AbstractFloat
    try
        if !isnothing(encoding_weights)
            length(encoding_weights) == size(Data, 1) == length(weight) ||
                throw(DimensionMismatch("Encoding row factors must match data rows and weights"))
            eltype(encoding_weights) in (T, Complex{T}) ||
                throw(ArgumentError("Encoding row factors must match operator precision"))
            all(isfinite, encoding_weights) || throw(ArgumentError("Encoding row factors must be finite"))
        end
        local_channels = HOOp isa HighOrderLowRankOp && local_channel_storage(HOOp.normal_backend.options)
        scheduled_rank = HOOp isa HighOrderLowRankOp && HOOp.normal_backend.distribution === :rank &&
            haskey(HOOp.normal_backend.options, :schedule)
        if local_channels || scheduled_rank
            CUDA.device!(HOOp.normal_backend.primary_gpu)
        elseif HOOp isa HighOrderLowRankOp && HOOp.q isa CuArray
            primary_gpu = first(HOOp.normal_backend.gpus)
            CUDA.device!(primary_gpu)
            CUDA.device_synchronize(; blocking=true)

            # A previous large operator can become unreachable only after a
            # top-level `HOOp = HighOrderLowRankOp(...)` assignment completes.
            # Collect it before the channel-distributed normal backend
            # replicates q, basis, csm, and NFFT workspaces across GPUs.
            GC.gc(true)
            CUDA.device!(primary_gpu)
        end

        recoParams = merge(defaultRecoParams(), recParams)

        is_cgnr = get(recParams, :solver, nothing) === CGNR
        x0 = is_cgnr ? pop!(recoParams, :x0, 0) : 0
        if !(x0 isa Number)
            x0 isa AbstractArray && length(x0) == size(HOOp, 2) &&
                (x0 isa AbstractVector || size(x0) == Tuple(recParams[:reconSize])) ||
                throw(DimensionMismatch("x0 must be a full image or a vector of length $(size(HOOp, 2))"))
        end
        zero_start = iszero(x0)
        if !zero_start && (scheduled_rank || (local_channels && Data isa Matrix))
            throw(ArgumentError("scheduled rank and host channel CGNR require a zero initial image"))
        end
        plain_cgnr = is_cgnr &&
            get(recoParams, :normalizeReg, nothing) isa NoNormalization
        if (local_channels && Data isa Matrix) ||
                (scheduled_rank && plain_cgnr && Data isa Union{Matrix,CuMatrix})
            plain_cgnr ||
                throw(ArgumentError("host channel data require CGNR with NoNormalization(); use CUDA inputs for other solvers"))
            size(Data) == (HOOp.nSam * HOOp.nDyn, HOOp.nCha) && length(weight) == size(Data,1) ||
                throw(DimensionMismatch("inconsistent channel data or weights"))
            # Only the encoding carries the extra factor f. With f, form
            # conj(w*f)*w on the host and skip weighting in the adjoint.
            w = Array(weight)
            weighted_rhs = isnothing(encoding_weights)
            operator_weight = weighted_rhs ? w : w .* Array(encoding_weights)
            weights2 = abs2.(operator_weight)
            if !weighted_rhs
                host_data = Data isa CuMatrix ? Array(Data) : Data
                Data = (conj.(operator_weight) .* w) .* host_data
            end
            masked = scheduled_rank && HOOp.nVox < size(HOOp, 2) &&
                use_masked_rank_cgnr(recoParams, HOOp.nVox, x0)
            normal = masked ? masked_rank_normal(HOOp, weights2) : normalOperator(HOOp, weights2)
            if masked
                rhs = masked_rank_rhs(HOOp, vec(Data); weighted_rhs)
            else
                rhs = CuVector{Complex{T}}(undef, size(HOOp, 2))
                if scheduled_rank
                    rank_shared_adjoint!(rhs, HOOp, vec(Data); weighted_rhs)
                else
                    multi_gpu_highorder_adjoint!(rhs, HOOp.normal_backend.operator.state, vec(Data); weighted_rhs)
                end
            end
            solver = createLinearSolver(CGNR; AHA=normal, reg=recParams[:reg], recoParams...)
            x = solve!(solver, rhs)
            return reshape(masked ? expand_rank_image(HOOp, x) : Array(x), recParams[:reconSize])
        end

        _, nCha = size(Data)
        Data = vec(Data) .* repeat(weight, nCha)
        operator_weight = isnothing(encoding_weights) ? weight : weight .* encoding_weights
        W = WeightingOp(Complex{T}; weights=operator_weight, rep=nCha)
        E = ∘(W, HOOp)
        EᴴE = normalOperator(E)
        if zero_start
            solver = createLinearSolver(recParams[:solver], E; AHA=EᴴE, reg=recParams[:reg], recoParams...)
            x = solve!(solver, Data)
        else
            x = cgnr_from_image(E, EᴴE, Data, x0, recoParams)
        end
        return Array(reshape(x, recParams[:reconSize]))
    finally
        if release_backend && HOOp isa HighOrderLowRankOp
            release_highorder_normal_backend!(HOOp)
        end
    end
end
