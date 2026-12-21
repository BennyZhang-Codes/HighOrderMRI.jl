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

For CUDA low-rank reconstruction and resident explicit backends, pass data
and weights as CUDA arrays on the primary GPU to match the solver's CUDA
storage. With the optional `channel_storage=:local` backend, CGNR with
`NoNormalization()` also accepts a CPU data matrix and raw weights. Each
worker forms its part of the weighted right-hand side from its own coils.

For `HighOrderLowRankOp`, the first normal request initializes the workers.
Local channel and rank execution can also start on a forward or adjoint
request. By default, the wrapper releases the owned backend in a
`finally` block, including when reconstruction throws an exception.

Set `release_backend=false` to retain that backend for another reconstruction
with the same operator and weights. Call `close(HOOp)` after its final use.
Backend release retains the parent's factor arrays and per-readout source
queue; `close(HOOp)` also releases that queue. Later use of the parent can
recreate these resources lazily. To change normal weights while retaining
a distributed parent or batched `:single` operator, release the old backend
first and obtain a fresh normal view. Standard `:single` has no owned backend.

Resident explicit operators require a separate `close(HOOp)` after their
final use; this keyword handles only low-rank distributed backends.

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
        if local_channels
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

        if local_channels && Data isa Matrix
            recParams[:solver] === CGNR && recoParams[:normalizeReg] isa NoNormalization ||
                throw(ArgumentError("host channel data require CGNR with NoNormalization(); use CUDA inputs for other solvers"))
            size(Data) == (HOOp.nSam * HOOp.nDyn, HOOp.nCha) && length(weight) == size(Data,1) ||
                throw(DimensionMismatch("inconsistent channel data or weights"))
            # Only the encoding carries the extra row factor. The RHS needs
            # conj(w*f)*w, while the normal uses abs2(w*f).
            w = Array(weight)
            operator_weight = isnothing(encoding_weights) ? w : w .* Array(encoding_weights)
            normal = normalOperator(HOOp, abs2.(operator_weight))
            rhs = CuVector{Complex{T}}(undef, size(HOOp, 2))
            if !isnothing(encoding_weights)
                Data = (conj.(operator_weight) .* w) .* Data
            end
            multi_gpu_highorder_adjoint!(rhs, HOOp.normal_backend.operator.state, vec(Data);
                weighted_rhs=isnothing(encoding_weights))
            solver = createLinearSolver(CGNR; AHA=normal, reg=recParams[:reg], recoParams...)
            return Array(reshape(solve!(solver, rhs), recParams[:reconSize]))
        end

        _, nCha = size(Data)
        Data = vec(Data) .* repeat(weight, nCha)
        operator_weight = isnothing(encoding_weights) ? weight : weight .* encoding_weights
        W = WeightingOp(Complex{T}; weights=operator_weight, rep=nCha)
        E = ∘(W, HOOp)
        EᴴE = normalOperator(E)
        solver = createLinearSolver(recParams[:solver], E; AHA=EᴴE, reg=recParams[:reg], recoParams...,)
        x = solve!(solver, Data)
        return Array(reshape(x, recParams[:reconSize]))
    finally
        if release_backend && HOOp isa HighOrderLowRankOp
            release_highorder_normal_backend!(HOOp)
        end
    end
end
