using Adapt

const _PACKED_SPATIAL_LIMIT = Int32(8388607)
const _PACKED_SPATIAL_BLOCK = 32

_packed_spatial_is_cuda(a::CuArray) = true
_packed_spatial_is_cuda(a::AbstractArray) = parent(a) === a ? false : _packed_spatial_is_cuda(parent(a))

"""
    PackedSpatialBasis{T}(payload, scales, nvox, rank)

Uniform 24-bit real and 24-bit imaginary spatial factors. Each mode occupies
`6nvox` little-endian bytes. `scales` has shape `(cld(nvox,32), rank)`, matching
the frozen mode-major FP32 scale layout. Scalar indexing decodes one value;
conversion to `Complex{T}` follows the FP32 reconstruction arithmetic.
"""
struct PackedSpatialBasis{T<:AbstractFloat,P<:AbstractVector{UInt8},S<:AbstractMatrix{Float32}} <: AbstractMatrix{Complex{T}}
    payload::P
    scales::S
    nvox::Int
    rank::Int
end

function PackedSpatialBasis{T}(payload::AbstractVector{UInt8}, scales::AbstractMatrix{Float32},
    nvox::Integer, rank::Integer) where {T<:AbstractFloat}
    T in (Float32, Float64) || throw(ArgumentError("packed factors support Float32 and Float64"))
    nvox >= 0 && rank >= 0 || throw(ArgumentError("packed dimensions must be nonnegative"))
    length(payload) == 6BigInt(nvox)*rank || throw(DimensionMismatch("packed payload length"))
    size(scales) == (cld(nvox, 32), rank) || throw(DimensionMismatch("packed scale dimensions"))
    return PackedSpatialBasis{T,typeof(payload),typeof(scales)}(payload, scales, Int(nvox), Int(rank))
end

Base.size(S::PackedSpatialBasis) = (S.nvox, S.rank)
Base.IndexStyle(::Type{<:PackedSpatialBasis}) = IndexCartesian()

Base.@propagate_inbounds function Base.getindex(S::PackedSpatialBasis{T}, v::Integer, r::Integer) where T
    @boundscheck checkbounds(S, v, r)
    @inbounds begin
        i = ((r - 1)*S.nvox + v - 1)*6 + 1
        real_code = UInt32(S.payload[i]) | (UInt32(S.payload[i+1]) << 8) |
            (UInt32(S.payload[i+2]) << 16)
        imag_code = UInt32(S.payload[i+3]) | (UInt32(S.payload[i+4]) << 8) |
            (UInt32(S.payload[i+5]) << 16)
        scale = S.scales[((v - 1) >> 5) + 1, r]
        # Widen only after multiplying in FP32, including Float64 operators.
        x = Float32(Int32(real_code) - _PACKED_SPATIAL_LIMIT) * scale
        y = Float32(Int32(imag_code) - _PACKED_SPATIAL_LIMIT) * scale
        return Complex{T}(x, y)
    end
end

function Adapt.adapt_structure(to, S::PackedSpatialBasis{T}) where T
    payload, scales = Adapt.adapt(to, S.payload), Adapt.adapt(to, S.scales)
    # The device constructor must not run host validation or allocate BigInts.
    return PackedSpatialBasis{T,typeof(payload),typeof(scales)}(payload, scales, S.nvox, S.rank)
end

_packed_spatial_as_type(::Type{T}, S::PackedSpatialBasis) where {T<:AbstractFloat} =
    PackedSpatialBasis{T}(S.payload, S.scales, S.nvox, S.rank)

function _packed_spatial_allocate(::Type{T}, nvox::Integer, rank::Integer,
    array_type::Type{<:AbstractArray}=Array) where {T<:AbstractFloat}
    array_type in (Array, CuArray) || throw(ArgumentError("packed backend must be Array or CuArray"))
    nvox >= 0 && rank >= 0 || throw(ArgumentError("packed dimensions must be nonnegative"))
    bytes = Base.checked_mul(Base.checked_mul(Int(nvox), Int(rank)), 6)
    payload = array_type{UInt8}(undef, bytes)
    try
        scales = array_type{Float32}(undef, cld(nvox, 32), rank)
        return PackedSpatialBasis{T}(payload, scales, nvox, rank)
    catch
        payload isa CuArray && CUDA.unsafe_free!(payload)
        rethrow()
    end
end

"""Copy packed ownership to the requested backend without decoding any values."""
function _packed_spatial_to_backend(S::PackedSpatialBasis{T}, array_type::Type{<:AbstractArray}) where T
    array_type in (Array, CuArray) || throw(ArgumentError("packed backend must be Array or CuArray"))
    # copy guarantees ownership even when the requested backend is unchanged.
    payload = S.payload isa array_type ? copy(S.payload) : array_type(S.payload)
    scales = nothing
    try
        scales = S.scales isa array_type ? copy(S.scales) : array_type(S.scales)
        return PackedSpatialBasis{T}(payload, scales, S.nvox, S.rank)
    catch
        payload isa CuArray && CUDA.unsafe_free!(payload)
        scales isa CuArray && CUDA.unsafe_free!(scales)
        rethrow()
    end
end

"""Borrow resident storage using separate CUDA array handles without copying it."""
function _packed_spatial_borrow(S::PackedSpatialBasis{T}) where T
    return PackedSpatialBasis{T}(view(S.payload, :), view(S.scales, :, :), S.nvox, S.rank)
end

function _packed_spatial_release!(S::PackedSpatialBasis)
    if S.payload isa CuArray
        CUDA.unsafe_free!(S.payload)
        CUDA.unsafe_free!(S.scales)
    end
    return nothing
end

release_worker_buffer!(S::PackedSpatialBasis) = _packed_spatial_release!(S)

Base.copy(S::PackedSpatialBasis) = _packed_spatial_to_backend(S, S.payload isa CuArray ? CuArray : Array)

function _packed_spatial_rank_copy(S::PackedSpatialBasis{T}, ranks,
    array_type::Type{<:AbstractArray}=S.payload isa CuArray ? CuArray : Array) where T
    selected = ranks isa Colon ? (1:S.rank) : ranks isa UnitRange{Int} ? ranks : Int.(collect(ranks))
    all(r -> 1 <= r <= S.rank, selected) || throw(BoundsError(S, (:, selected)))
    result = _packed_spatial_allocate(T, S.nvox, length(selected), array_type)
    nblocks = cld(S.nvox, 32)
    try
        # Each mode starts a new scale group, even after a partial block.
        # A contiguous shard therefore needs just two transfers.
        if selected isa UnitRange && !isempty(selected)
            offset = first(selected)-1
            copyto!(result.payload, 1, S.payload, offset*6S.nvox+1, length(result.payload))
            copyto!(result.scales, 1, S.scales, offset*nblocks+1, length(result.scales))
        else
            for (column, rank) in enumerate(selected)
                copyto!(result.payload, (column-1)*6S.nvox+1, S.payload, (rank-1)*6S.nvox+1, 6S.nvox)
                copyto!(result.scales, (column-1)*nblocks+1, S.scales, (rank-1)*nblocks+1, nblocks)
            end
        end
    catch
        _packed_spatial_release!(result)
        rethrow()
    end
    return result
end

@inline function _packed_spatial_codes(z, scale)
    bound = Float32(_PACKED_SPATIAL_LIMIT)
    x = round(Int32, clamp(Float32(real(z)) / scale, -bound, bound)) + _PACKED_SPATIAL_LIMIT
    y = round(Int32, clamp(Float32(imag(z)) / scale, -bound, bound)) + _PACKED_SPATIAL_LIMIT
    return UInt64(x) | (UInt64(y) << 24)
end

@inline function _packed_spatial_store!(payload, position, word)
    @inbounds for byte in 0:5
        payload[position+byte] = UInt8((word >> (8byte)) & 0xff)
    end
    return nothing
end

function _packed_spatial_encode_cpu!(S, tile, first_voxel)
    n = size(tile, 1)
    for r in 1:S.rank, block in 1:cld(n, 32)
        lo, hi = 32block-31, min(32block, n)
        largest = 0f0
        @inbounds for v in lo:hi
            z = tile[v, r]
            largest = max(largest, abs(Float32(real(z))), abs(Float32(imag(z))))
        end
        scale = largest > 0f0 ? largest / Float32(_PACKED_SPATIAL_LIMIT) : 1f0
        @inbounds S.scales[(first_voxel-1)÷32+block, r] = scale
        @inbounds for v in lo:hi
            word = _packed_spatial_codes(tile[v, r], scale)
            _packed_spatial_store!(S.payload, ((r-1)*S.nvox+first_voxel+v-2)*6+1, word)
        end
    end
    return nothing
end

function _packed_spatial_encode_kernel!(S, tile, first_voxel, n)
    lane, column = threadIdx().x, (blockIdx().y-1)*blockDim().y+threadIdx().y
    v = (blockIdx().x-1)*32+lane
    valid = v <= n && column <= S.rank
    z = valid ? @inbounds(tile[v, column]) : ComplexF32(0)
    largest = max(abs(Float32(real(z))), abs(Float32(imag(z))))
    for offset in (16, 8, 4, 2, 1)
        largest = max(largest, CUDA.shfl_xor_sync(CUDA.FULL_MASK, largest, Int32(offset)))
    end
    scale = largest > 0f0 ? largest / Float32(_PACKED_SPATIAL_LIMIT) : 1f0
    if valid
        word = _packed_spatial_codes(z, scale)
        _packed_spatial_store!(S.payload, ((column-1)*S.nvox+first_voxel+v-2)*6+1, word)
    end
    if lane == 1 && column <= S.rank
        @inbounds S.scales[(first_voxel-1)÷32+blockIdx().x, column] = scale
    end
    return nothing
end

"""Encode one 32-row-aligned tile; only the global final tile may be short."""
function _packed_spatial_encode_tile!(S::PackedSpatialBasis, tile, first_voxel::Integer)
    n = size(tile, 1)
    size(tile, 2) == S.rank || throw(DimensionMismatch("packed tile rank"))
    first_voxel >= 1 && (first_voxel-1)%32 == 0 ||
        throw(ArgumentError("packed tile must start at a 32-voxel boundary"))
    first_voxel+n-1 <= S.nvox || throw(BoundsError(S, (first_voxel:first_voxel+n-1, :)))
    n%32 == 0 || first_voxel+n-1 == S.nvox ||
        throw(ArgumentError("only the final packed tile may have fewer than 32 rows"))
    (n == 0 || S.rank == 0) && return nothing
    if S.payload isa CuArray
        @cuda threads=(32, 8) blocks=(cld(n, 32), cld(S.rank, 8)) _packed_spatial_encode_kernel!(S, tile, Int(first_voxel), n)
    else
        _packed_spatial_encode_cpu!(S, tile, Int(first_voxel))
    end
    return nothing
end

"""Copy an independently encoded aligned tile into global compressed storage."""
function _packed_spatial_copy_tile!(destination::PackedSpatialBasis, source::PackedSpatialBasis,
    first_voxel::Integer)
    destination.rank == source.rank || throw(DimensionMismatch("packed tile rank"))
    first_voxel >= 1 && (first_voxel-1)%32 == 0 || throw(ArgumentError("unaligned packed tile"))
    first_voxel+source.nvox-1 <= destination.nvox || throw(BoundsError(destination, (first_voxel, :)))
    source.nvox%32 == 0 || first_voxel+source.nvox-1 == destination.nvox ||
        throw(ArgumentError("only the final packed tile may be short"))
    count = cld(source.nvox, 32)
    destination_blocks = cld(destination.nvox, 32)
    for r in 1:destination.rank
        copyto!(destination.payload, ((r-1)*destination.nvox+first_voxel-1)*6+1,
            source.payload, (r-1)*source.nvox*6+1, source.nvox*6)
        copyto!(destination.scales, (r-1)*destination_blocks+(first_voxel-1)÷32+1,
            source.scales, (r-1)*count+1, count)
    end
    return nothing
end

function _packed_spatial_decode_kernel!(output, S, rows, columns)
    i = (blockIdx().x-1)*blockDim().x+threadIdx().x
    if i <= length(output)
        v = (i-1)%length(rows)+1
        r = (i-1)÷length(rows)+1
        @inbounds output[v, r] = S[rows[v], columns[r]]
    end
    return nothing
end

"""Decode just the requested audit block, preserving its order and duplicates."""
function _packed_spatial_block(S::PackedSpatialBasis{T}, ids, ranks=:) where T
    rows = Int.(collect(ids))
    columns = ranks isa Colon ? collect(1:S.rank) : Int.(collect(ranks))
    all(v -> 1 <= v <= S.nvox, rows) || throw(BoundsError(S, (rows, columns)))
    all(r -> 1 <= r <= S.rank, columns) || throw(BoundsError(S, (rows, columns)))
    if S.payload isa CuArray
        output = CuMatrix{Complex{T}}(undef, length(rows), length(columns))
        if !isempty(output)
            gpu_rows, gpu_columns = CuArray(rows), CuArray(columns)
            try
                @cuda threads=256 blocks=cld(length(output), 256) _packed_spatial_decode_kernel!(output, S, gpu_rows, gpu_columns)
            finally
                CUDA.unsafe_free!(gpu_rows)
                CUDA.unsafe_free!(gpu_columns)
            end
        end
        return output
    end
    output = Matrix{Complex{T}}(undef, length(rows), length(columns))
    @inbounds for (r, column) in enumerate(columns), (v, row) in enumerate(rows)
        output[v, r] = S[row, column]
    end
    return output
end

function _packed_spatial_pack(tile; T::Type{<:AbstractFloat}=Float32)
    all(z -> isfinite(Float32(real(z))) && isfinite(Float32(imag(z))), tile) ||
        throw(ArgumentError("packed spatial values must be finite in Float32"))
    result = _packed_spatial_allocate(T, size(tile)..., _packed_spatial_is_cuda(tile) ? CuArray : Array)
    _packed_spatial_encode_tile!(result, tile, 1)
    return result
end
