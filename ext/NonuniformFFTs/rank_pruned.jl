# One FFT volume per rank worker, shared by every local mode and coil.
# The same point table serves both native kernels (deps/pruned_fft/highorder_rank.cu).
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

function kernel_rank_points!(records, codes, offsets, fold, kernels, mode, points, dims, permutation)
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if i <= length(codes)
        @inbounds tile, offset = codes[i]
        @inbounds j = 1 + offset + offsets[tile]
        table = NonuniformFFTs.get_inds_vals_gpu(fold, kernels, mode, points, dims, i)
        x, y, z = map(t -> rem(Int32(first(t)), 8), table)
        # Indices are zero based. Preserve their bits even for ADC counts above 2^24.
        @inbounds begin
            sample = isnothing(permutation) ? i : permutation[i]
            records[1,j] = reinterpret(Float32, Int32(sample-1))
            records[2,j] = reinterpret(Float32, Int32(x + 13*(y + 13*z)))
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

function rank_point_table(p, dims, nt)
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
            p.point_transform_fold, p.kernels, p.kernel_evalmode, p.points, dims, perm)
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
    fft = native_module = records = tiles = index = bf = ba = nothing
    try
        native_module = CD.CuModule(read(options.native_ptx, String))
        gather = CD.CuFunction(native_module, "rank_gather4")
        spread = CD.CuFunction(native_module, "rank_output216")
        (; records, tiles) = rank_point_table(p, dims, nt)
        index = CuVector{Int32}(undef, nv)
        bf = CuVector{Float32}(undef, nv)
        ba = similar(bf)
        phi = map(NonuniformFFTs.fourier_coefficients, p.kernels)
        scale = Float32(prod(n -> 2π/n, dims))
        @cuda threads=256 blocks=cld(nv,256) kernel_spatial_maps!(index, (), bf,
            mask_idx, p.index_map, phi, map(length,p.index_map), dims, nv, ba, scale)
        prefactor = Float32(prod(map(NonuniformFFTs.Kernels.gridstep, p.kernels)))
        fft = PrunedFFTPlan(buffer, options.vkfft_library, left, right)
        return RankPrunedWorkspace(fft, buffer, native_module, gather, spread, records, tiles,
            index, bf, ba, prefactor, false)
    catch
        isnothing(fft) || close(fft)
        isnothing(native_module) || finalize(native_module)
        for a in (buffer, records, tiles, index, bf, ba)
            isnothing(a) || CUDA.unsafe_free!(a)
        end
        rethrow()
    end
end

function kernel_rank_pad!(grid, index, scale, x, basis, r, coil)
    v = (blockIdx().x-1)*blockDim().x + threadIdx().x
    if v <= length(index)
        @inbounds grid[index[v]] = scale[v]*(x[v]*conj(basis[v,r])*coil[v])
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

function H.rank_shared_local_forward!(shard::H.RankSharedShard, w::RankPrunedWorkspace)
    work = shard.workspace
    nx, ny, nz, _ = Int32.(size(w.buffer))
    types = Tuple{RankGridArgs.parameters...,Float32}
    fill!(work.k_channel, 0)
    for r in axes(shard.q, 2)
        fill!(w.buffer, 0)
        @cuda threads=256 blocks=cld(length(w.index),256) kernel_rank_pad!(
            w.buffer, w.index, w.forward_scale, work.x_input, shard.basis, r, shard.coil)
        PrunedFFTTransform(w.fft, Int32(1))*w.buffer
        CD.cudacall(w.gather, types, work.k_signal, w.buffer, w.records, w.tiles, nx, ny, nz, w.prefactor;
            threads=256, blocks=length(w.tiles), stream=CUDA.stream())
        @views @. work.k_channel += work.k_signal * shard.q[:,r]
    end
    return work.k_channel
end

function H.rank_shared_local_adjoint!(shard::H.RankSharedShard, w::RankPrunedWorkspace)
    work = shard.workspace
    nx, ny, nz, _ = Int32.(size(w.buffer))
    for r in axes(shard.q, 2)
        @views @. work.k_weighted = work.k_channel * conj(shard.q[:,r])
        fill!(w.buffer, 0)
        CD.cudacall(w.spread, RankGridArgs, w.buffer, work.k_weighted, w.records, w.tiles, nx, ny, nz;
            threads=256, blocks=length(w.tiles), stream=CUDA.stream())
        PrunedFFTTransform(w.fft, Int32(-1))*w.buffer
        @cuda threads=256 blocks=cld(length(w.index),256) kernel_rank_crop!(
            work.x_output, w.buffer, w.index, w.adjoint_scale, shard.basis, r, shard.coil)
    end
    return nothing
end
