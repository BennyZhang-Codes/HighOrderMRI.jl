# One FFT volume per rank worker, shared by every local mode and coil.
# The same point table serves all rank kernels (deps/pruned_fft/highorder_rank.cu).
mutable struct RankPrunedWorkspace{M,F}
    fft::PrunedFFTPlan
    buffer::CuArray{ComplexF32,4}
    native_module::M
    gather::F
    spread::F
    records::CuMatrix{Float32}
    tiles::CuVector{NTuple{4,Int32}}
    index::CuVector{Int32}
    forward_scale::CuVector{Float32}
    adjoint_scale::CuVector{Float32}
    prefactor::Float32
    fused::Bool
    packed_origins::Bool
    bitmap::Union{Nothing,CuVector{UInt64}}
    origins::Union{Nothing,CuVector{NTuple{4,Int16}}}
    released::Bool
end

function Base.close(w::RankPrunedWorkspace)
    w.released && return nothing
    w.released = true
    try
        close(w.fft)
    finally
        try
            finalize(w.native_module)
        finally
            # reinterpret created a separate CuArray reference. The shard
            # still owns k_weighted and releases its reference separately.
            isnothing(w.bitmap) || CUDA.unsafe_free!(w.bitmap)
            isnothing(w.origins) || CUDA.unsafe_free!(w.origins)
            for a in (w.buffer, w.records, w.tiles, w.index, w.forward_scale, w.adjoint_scale)
                CUDA.unsafe_free!(a)
            end
        end
    end
    return nothing
end

function kernel_rank_bins!(codes, counts, fold, kernels, mode, points, dims, bins)
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if i <= length(codes)
        origin = ntuple(Val(3)) do d
            Int32(first(NonuniformFFTs.get_inds_vals_gpu(fold, kernels[d], mode, points[d], dims[d], i)))
        end
        x, y, z = map(i -> div(i, Int32(8)), origin)
        tile = Int32(1) + x + bins[1]*(y + bins[2]*z)
        offset = CUDA.atomic_add!(pointer(counts, tile), Int32(1))
        @inbounds codes[i] = (tile, offset)
    end
    return nothing
end

function kernel_rank_points!(records, codes, offsets, fold, kernels, mode, points, dims, permutation, packed)
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if i <= length(codes)
        @inbounds tile, offset = codes[i]
        @inbounds j = 1 + offset + offsets[tile]
        table = NonuniformFFTs.get_inds_vals_gpu(fold, kernels, mode, points, dims, i)
        x, y, z = map(t -> Int32(first(t)), table)
        origin = packed ? (x | (y << 10) | (z << 20)) :
            (x & Int32(7)) + Int32(13)*((y & Int32(7)) + Int32(13)*(z & Int32(7)))
        # Indices are zero based. Preserve their bits even for ADC counts above 2^24.
        @inbounds begin
            sample = isnothing(permutation) ? i : permutation[i]
            records[1,j] = reinterpret(Float32, Int32(sample-1))
            records[2,j] = reinterpret(Float32, Int32(origin))
            for d in 1:3, k in 1:6
                records[2+6*(d-1)+k,j] = last(table[d])[k]
            end
        end
    end
    return nothing
end

# Shared by rank workers and the optional four-coil cooperative gather.
function validate_pruned_point_table(p, dims, nt)
    minimum(dims) >= 13 && maximum(dims) < 32767 && prod(dims) < typemax(Int32) ||
        throw(ArgumentError("unsupported pruned interpolation grid $dims"))
    0 < 20nt < typemax(Int32) || throw(ArgumentError("pruned point table exceeds Int32 indexing"))
    all(k -> NonuniformFFTs.Kernels.half_support(k) == 3, p.kernels) ||
        throw(ArgumentError("pruned point tables require NUFFT half-support 3"))
    return nothing
end

function rank_point_table(p, dims, nt; packed=false)
    bins = Int32.(cld.(dims, 8))
    counts = CUDA.zeros(Int32, prod(bins))
    codes = offsets = records = nothing
    try
        codes = CuVector{NTuple{2,Int32}}(undef, nt)
        @cuda threads=256 blocks=cld(nt,256) kernel_rank_bins!(codes, counts, p.point_transform_fold,
            p.kernels, p.kernel_evalmode, p.points, dims, bins)
        sizes = Array(counts)
        starts = cumsum(sizes) .- sizes
        tiles = NTuple{4,Int32}[]
        for (tile, n) in enumerate(sizes)
            n == 0 && continue
            x = rem(tile-1, bins[1])*8
            y = rem(div(tile-1, bins[1]), bins[2])*8
            z = div(tile-1, bins[1]*bins[2])*8
            for j in 0:256:n-1
                push!(tiles, (starts[tile]+j, starts[tile]+min(j+256,n), x + (y << 16), z))
            end
        end
        offsets = CuArray(Int32.(starts))
        records = CuMatrix{Float32}(undef, 20, nt)
        perm = Bool(NonuniformFFTs.get_sort_points(p.blocks)) ? NonuniformFFTs.get_pointperm(p.blocks) : nothing
        @cuda threads=256 blocks=cld(nt,256) kernel_rank_points!(records, codes, offsets,
            p.point_transform_fold, p.kernels, p.kernel_evalmode, p.points, dims, perm, packed)
        return (; records, tiles=CuArray(tiles))
    catch
        isnothing(records) || CUDA.unsafe_free!(records)
        rethrow()
    finally
        for a in (counts, codes, offsets)
            isnothing(a) || CUDA.unsafe_free!(a)
        end
    end
end

function rank_kernels(native_module, fused, dims)
    # Both kernels must agree on the second field of each point record.
    if fused && maximum(dims) <= 1024
        try
            return CD.CuFunction(native_module, "rank_gather4_q_packed"),
                CD.CuFunction(native_module, "rank_output216_q_packed"), true
        catch err
            err isa CUDA.CuError && err.code == CD.CUDA_ERROR_NOT_FOUND || rethrow()
        end
    end
    try
        gather = CD.CuFunction(native_module, fused ? "rank_gather4_q" : "rank_gather4")
        spread = CD.CuFunction(native_module, fused ? "rank_output216_q" : "rank_output216")
        return gather, spread, false
    catch err
        err isa CUDA.CuError && err.code == CD.CUDA_ERROR_NOT_FOUND || rethrow()
        throw(ArgumentError("native_ptx is missing rank kernels. Rebuild it with deps/pruned_fft/build.sh"))
    end
end

# One word per 32 source pixels. The low bits mark occupied pixels. The
# high bits count preceding voxels in the original Packed24 / dense ordering.
function kernel_rank_bitmap!(words, mask, n)
    v = (blockIdx().x-Int32(1))*blockDim().x + threadIdx().x
    if v <= length(mask)
        @inbounds pixel = mask[v]
        @inbounds prev = v == 1 ? Int32(0) : mask[v-Int32(1)]
        if !(1 <= pixel <= n && prev < pixel)
            CUDA.atomic_or!(pointer(words, length(words)), UInt64(1))
            return nothing
        end
        i = pixel-Int32(1)
        b = i >>> 5
        bit = UInt64(1) << (i & Int32(31))
        prefix = prev <= (b << 5) ? (UInt64(v-Int32(1)) << 32) : UInt64(0)
        CUDA.atomic_or!(pointer(words, b+Int32(1)), prefix | bit)
    end
    return nothing
end

function rank_bitmap(mask, index_map, dims)
    isempty(mask) && return nothing
    # The pruned forward FFT ignores the zero interval. Only skip the full
    # clear when every axis maps the source onto its exact complement.
    for d in 1:3
        indices = Array(index_map[d])
        h = length(indices) ÷ 2
        all(i -> indices[i] == mod(i-1-h, dims[d])+1, eachindex(indices)) || return nothing
    end
    n = prod(length, index_map)
    count = cld(n, 32) + 1
    reusable = coalesce(CUDA.cached_memory() - CUDA.used_memory(), 0)
    sizeof(UInt64)*count <= CUDA.free_memory() + reusable || return nothing
    words = CUDA.zeros(UInt64, count)
    try
        @cuda threads=256 blocks=cld(length(mask),256) kernel_rank_bitmap!(words, mask, Int32(n))
        # A nonascending mask needs the original explicit index map.
        invalid = only(copyto!(Vector{UInt64}(undef,1), 1, words, length(words), 1))
        iszero(invalid) && return words
    catch
        CUDA.unsafe_free!(words)
        rethrow()
    end
    CUDA.unsafe_free!(words)
    return nothing
end

function H.rank_pruned_workspace(plan::NonuniformFFTs.NFFTPlan{Float32,3}, mask_idx, options)
    p = plan.p
    grid = only(p.data.us)
    dims = size(grid)
    nt, nv = length(first(p.points)), length(mask_idx)
    validate_pruned_point_table(p, dims, nt)
    # A previous workspace may have returned buffers to the pool, not the driver.
    reusable = coalesce(CUDA.cached_memory() - CUDA.used_memory(), 0)
    80nt + 12nv <= CUDA.free_memory() + reusable ||
        throw(ArgumentError("insufficient device memory for rank interpolation tables"))

    left, right = pruned_zero_intervals(p)
    buffer = reshape(grid, dims..., 1)
    fft = native_module = records = tiles = index = bf = ba = bitmap = nothing
    try
        native_module = CD.CuModule(read(options.native_ptx, String))
        fused = haskey(options, :schedule)
        gather, spread, packed = rank_kernels(native_module, fused, dims)
        (; records, tiles) = rank_point_table(p, dims, nt; packed)
        index = CuVector{Int32}(undef, nv)
        bf = CuVector{Float32}(undef, nv)
        ba = similar(bf)
        phi = map(NonuniformFFTs.fourier_coefficients, p.kernels)
        scale = Float32(prod(n -> 2π/n, dims))
        @cuda threads=256 blocks=cld(nv,256) kernel_spatial_maps!(index, (), bf,
            mask_idx, p.index_map, phi, map(length,p.index_map), dims, nv, ba, scale)
        prefactor = Float32(prod(map(NonuniformFFTs.Kernels.gridstep, p.kernels)))
        fft = PrunedFFTPlan(buffer, options.vkfft_library, left, right; aim_threads=fused ? 512 : 256)
        fused && (bitmap = rank_bitmap(mask_idx, p.index_map, dims))
        return RankPrunedWorkspace(fft, buffer, native_module, gather, spread, records, tiles,
            index, bf, ba, prefactor, fused, packed, bitmap, nothing, false)
    catch
        isnothing(fft) || close(fft)
        isnothing(native_module) || finalize(native_module)
        for a in (buffer, records, tiles, index, bf, ba, bitmap)
            isnothing(a) || CUDA.unsafe_free!(a)
        end
        rethrow()
    end
end

function kernel_rank_reorder!(dst, src, records, ::Val{restore}, offset=0, weights2=nothing) where {restore}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if i <= size(records, 2)
        @inbounds j = reinterpret(Int32, records[1,i]) + Int32(1)
        if restore
            @inbounds dst[j] = src[i]
        else
            # The weight belongs to the original ADC, before the worker permutation.
            @inbounds dst[i] = isnothing(weights2) ? src[offset+j] : src[offset+j] * weights2[j]
        end
    end
    return nothing
end

# One block per tile of up to 256 records. Keep the relative offset in
# records[2,:] for scatter and expand it once for the linear gather.
function kernel_rank_origins!(origins, records, tiles)
    @inbounds lo, hi, xy, zbase = tiles[blockIdx().x]
    i = lo + threadIdx().x
    if i <= hi
        @inbounds offset = reinterpret(Int32, records[2,i])
        x = (xy & Int32(65535)) + rem(offset, Int32(13))
        y = (xy >> 16) + rem(div(offset, Int32(13)), Int32(13))
        z = zbase + div(offset, Int32(169))
        @inbounds origins[i] = (Int16(x), Int16(y), Int16(z), Int16(0))
    end
    return nothing
end

function H.prepare_rank_fusion!(w::RankPrunedWorkspace, q, work)
    k_weighted = work.k_weighted
    w.fused && isnothing(w.origins) || throw(ArgumentError("unexpected rank fusion setup"))
    nt = size(w.records, 2)
    size(q, 1) == nt == length(k_weighted) || throw(DimensionMismatch("rank fusion requires all ADCs"))
    # The point order can differ across workers. Only permute the local copy of Q.
    for r in axes(q, 2)
        offset = (r-1)*nt
        @cuda threads=256 blocks=cld(nt,256) kernel_rank_reorder!(k_weighted, q, w.records, Val(false), offset)
        copyto!(q, offset+1, k_weighted, 1, nt)
    end
    if w.packed_origins
        # Reordering was the last use on this worker's stream.
        work.k_weighted = CuVector{ComplexF32}(undef, 0)
        CUDA.unsafe_free!(k_weighted)
    else
        w.origins = reinterpret(NTuple{4,Int16}, k_weighted)
        @cuda threads=256 blocks=length(w.tiles) kernel_rank_origins!(w.origins, w.records, w.tiles)
    end
    return nothing
end

function kernel_rank_pad!(grid, index, scale, x, basis, r, coil)
    v = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if v <= length(index)
        @inbounds grid[index[v]] = scale[v]*(x[v]*conj(basis[v,r])*coil[v])
    end
    return nothing
end

@inline function rank_shift(i, n, k)
    j = i - (n >>> 1)
    return ifelse(j < 0, j+k, j)
end

function kernel_rank_bitmap_pad!(grid, words, scale, x, basis, r, coil, ::Val{N}, ::Val{K}) where {N,K}
    i = (blockIdx().x-Int32(1))*blockDim().x + threadIdx().x-Int32(1)
    if i < prod(N)
        nx, ny, nz = Int32.(N)
        kx, ky, kz = Int32.(K)
        yz = div(i,nx)
        z = div(yz,ny)
        a = rank_shift(i-yz*nx,nx,kx)
        b = rank_shift(yz-z*ny,ny,ky)
        j = a + kx*(b + ky*rank_shift(z,nz,kz)) + Int32(1)
        @inbounds word = words[(i >>> 5)+Int32(1)]
        bit = UInt64(1) << (i & Int32(31))
        v = Int32(word >>> 32) + Int32(count_ones(word & (bit-UInt64(1)))) + Int32(1)
        @inbounds grid[j] = iszero(word & bit) ? zero(ComplexF32) : scale[v]*(x[v]*conj(basis[v,r])*coil[v])
    end
    return nothing
end

function kernel_rank_crop!(out, grid, index, scale, basis, r, coil)
    v = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if v <= length(index)
        @inbounds out[v] += (scale[v]*grid[index[v]])*conj(coil[v])*basis[v,r]
    end
    return nothing
end

const RankGridArgs = Tuple{CD.CuPtr{ComplexF32},CD.CuPtr{ComplexF32},CD.CuPtr{Float32},
    CD.CuPtr{NTuple{4,Int32}},Int32,Int32,Int32}
const RankFusedGatherArgs = Tuple{CD.CuPtr{ComplexF32},CD.CuPtr{ComplexF32},CD.CuPtr{Float32},
    CD.CuPtr{NTuple{4,Int16}},Int32,Int32,Int32,Int32,Float32,CD.CuPtr{ComplexF32}}
const RankPackedGatherArgs = Tuple{CD.CuPtr{ComplexF32},CD.CuPtr{ComplexF32},CD.CuPtr{Float32},
    Int32,Int32,Int32,Int32,Float32,CD.CuPtr{ComplexF32}}
const RankFusedSpreadArgs = Tuple{RankGridArgs.parameters...,CD.CuPtr{ComplexF32}}

function H.rank_shared_local_forward!(shard::H.RankSharedShard, w::RankPrunedWorkspace,
        local_ranks=axes(shard.q, 2), coil=shard.coil, channel=shard.workspace.k_channel)
    work = shard.workspace
    nx, ny, nz, _ = Int32.(size(w.buffer))
    nt = size(w.records, 2)
    fill!(w.fused ? work.k_signal : channel, 0)
    for r in local_ranks
        if isnothing(w.bitmap)
            fill!(w.buffer, 0)
            @cuda threads=256 blocks=cld(length(w.index),256) kernel_rank_pad!(
                w.buffer, w.index, w.forward_scale, work.x_input, shard.basis, r, coil)
        else
            @cuda threads=256 blocks=cld(prod(shard.grid_size),256) kernel_rank_bitmap_pad!(
                w.buffer, w.bitmap, w.forward_scale, work.x_input, shard.basis, r, coil,
                Val(shard.grid_size), Val((nx,ny,nz)))
        end
        PrunedFFTTransform(w.fft, Int32(1))*w.buffer
        if w.packed_origins
            CD.cudacall(w.gather, RankPackedGatherArgs, work.k_signal, w.buffer, w.records,
                Int32(nt), nx, ny, nz, w.prefactor, pointer(shard.q, 1+(r-1)*nt);
                threads=256, blocks=cld(nt,64), stream=CUDA.stream())
        elseif w.fused
            CD.cudacall(w.gather, RankFusedGatherArgs, work.k_signal, w.buffer, w.records,
                something(w.origins), Int32(nt), nx, ny, nz, w.prefactor, pointer(shard.q, 1+(r-1)*nt);
                threads=256, blocks=cld(nt,64), stream=CUDA.stream())
        else
            types = Tuple{RankGridArgs.parameters...,Float32}
            CD.cudacall(w.gather, types, work.k_signal, w.buffer, w.records, w.tiles, nx, ny, nz, w.prefactor;
                threads=256, blocks=length(w.tiles), stream=CUDA.stream())
            @views @. channel += work.k_signal * shard.q[:,r]
        end
    end
    if w.fused
        # Restore ADC order before this worker contributes to the inter-GPU sum.
        @cuda threads=256 blocks=cld(nt,256) kernel_rank_reorder!(channel, work.k_signal, w.records, Val(true))
    end
    return channel
end

function H.rank_shared_local_adjoint!(shard::H.RankSharedShard, w::RankPrunedWorkspace,
        local_ranks=axes(shard.q, 2), coil=shard.coil, channel=shard.workspace.k_channel, weighted::Bool=false)
    work = shard.workspace
    nx, ny, nz, _ = Int32.(size(w.buffer))
    nt = size(w.records, 2)
    if w.fused
        weights2 = weighted ? shard.weights2 : nothing
        @cuda threads=256 blocks=cld(nt,256) kernel_rank_reorder!(
            work.k_signal, channel, w.records, Val(false), 0, weights2)
    end
    for r in local_ranks
        fill!(w.buffer, 0)
        if w.fused
            CD.cudacall(w.spread, RankFusedSpreadArgs, w.buffer, work.k_signal, w.records, w.tiles,
                nx, ny, nz, pointer(shard.q, 1+(r-1)*nt);
                threads=256, blocks=length(w.tiles), stream=CUDA.stream())
        else
            @views @. work.k_weighted = channel * conj(shard.q[:,r])
            CD.cudacall(w.spread, RankGridArgs, w.buffer, work.k_weighted, w.records, w.tiles, nx, ny, nz;
                threads=256, blocks=length(w.tiles), stream=CUDA.stream())
        end
        PrunedFFTTransform(w.fft, Int32(-1))*w.buffer
        @cuda threads=256 blocks=cld(length(w.index),256) kernel_rank_crop!(
            work.x_output, w.buffer, w.index, w.adjoint_scale, shard.basis, r, coil)
    end
    return nothing
end
