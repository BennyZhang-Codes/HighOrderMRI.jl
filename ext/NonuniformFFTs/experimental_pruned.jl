# Experimental execution for the pinned NonuniformFFTs 0.9.6 plan layout.
# Native resources are supplied explicitly; normal_options=(;) never loads them.
const CD = parentmodule(CUDA.CuStream)

mutable struct PrunedFFTPlan
    library::Ptr{Cvoid}
    handle::Ptr{Cvoid}
    execute::Ptr{Cvoid}
    destroy::Ptr{Cvoid}
    context::CUDA.CuContext
    shape::NTuple{4,Int}
end

function PrunedFFTPlan(buffer, path, left, right; aim_threads=256)
    library = Libdl.dlopen(path, Libdl.RTLD_NOW | Libdl.RTLD_LOCAL)
    handle = C_NULL
    destroy = C_NULL
    try
        create = Libdl.dlsym(library, :joint_vkfft_create)
        execute = Libdl.dlsym(library, :joint_vkfft_execute)
        destroy = Libdl.dlsym(library, :joint_vkfft_destroy)
        result = Ref{Cint}()
        nx, ny, nz, batch = size(buffer)
        handle = ccall(create, Ptr{Cvoid},
            (UInt64,UInt64,UInt64,UInt64,CUDA.CuPtr{ComplexF32},CUDA.cuFFT.cudaStream_t,
             Cint,Cint,Cint,Ptr{UInt64},Ptr{UInt64},Ref{Cint}),
            nx,ny,nz,batch,buffer,CUDA.stream(),aim_threads,0,1,UInt64[left...],UInt64[right...],result)
        result[] == 0 && handle != C_NULL || error("Experimental VkFFT plan failed: $(result[])")
        plan = PrunedFFTPlan(library,handle,execute,destroy,CUDA.context(),size(buffer))
        finalizer(close,plan)
        return plan
    catch
        destroy_pruned_fft!(library, handle, destroy)
        rethrow()
    end
end

function destroy_pruned_fft!(library, handle, destroy)
    try
        handle == C_NULL || destroy == C_NULL || ccall(destroy, Cvoid, (Ptr{Cvoid},), handle)
    finally
        Libdl.dlclose(library)
    end
    return nothing
end

function Base.close(plan::PrunedFFTPlan)
    plan.handle == C_NULL && return nothing
    CUDA.context!(plan.context) do
        try
            CUDA.device_synchronize(; blocking=true)
        finally
            library, handle = plan.library, plan.handle
            plan.library = plan.handle = C_NULL
            destroy_pruned_fft!(library, handle, plan.destroy)
        end
    end
    return nothing
end

struct PrunedFFTTransform
    plan::PrunedFFTPlan
    direction::Cint
end

function Base.:*(transform::PrunedFFTTransform,buffer::CuArray{ComplexF32,4})
    plan = transform.plan
    plan.handle != C_NULL || error("Experimental VkFFT plan was closed")
    size(buffer) == plan.shape || throw(DimensionMismatch("experimental FFT buffer shape changed"))
    CUDA.context() == plan.context || throw(ArgumentError("experimental FFT used on the wrong CUDA context"))
    result = GC.@preserve plan ccall(plan.execute,Cint,
        (Ptr{Cvoid},CUDA.CuPtr{ComplexF32},CUDA.cuFFT.cudaStream_t,Cint),
        plan.handle,buffer,CUDA.stream(),transform.direction)
    result == 0 || error("Experimental VkFFT execution failed: $result")
    return buffer
end

mutable struct PrunedHighOrderExecution{M,F,A,T}
    fft::PrunedFFTPlan
    native_module::M
    gather::F
    spread::F
    point_table::T
    metadata::A
    zero_tiles::CuVector{Int32}
    image_to_fft::CuVector{Int32}
    image_to_mask::CuVector{Int32}
    coefficient_cache_bytes::Int
    fused::Bool
    released::Bool
end

fuses_temporal(execution::PrunedHighOrderExecution) = execution.fused

function release_pruned_resources!(buffers...; fft=nothing, native_module=nothing,
        point_table=nothing, execution=nothing, setup_failed=false)
    failures = CompositeException()
    function release(f, resource)
        isnothing(resource) && return nothing
        try
            f(resource)
        catch err
            if setup_failed
                # Preserve the constructor error and its backtrace.
                @warn "Failed to release a pruned FFT resource during setup" exception=(err, catch_backtrace())
            else
                push!(failures, err)
            end
        end
        return nothing
    end

    release(close, execution)
    release(close, fft)
    # finalize also removes the CuModule finalizer, preventing a second unload.
    release(finalize, native_module)
    if !isnothing(point_table)
        release(CUDA.unsafe_free!, point_table.records)
        release(CUDA.unsafe_free!, point_table.tiles)
    end
    for buffer in buffers
        # A cuFFT plan returns its handle to the CUDA.jl cache in its finalizer.
        # Run it once and unregister it before releasing the underlying grid.
        release(buffer isa NonuniformFFTs.AbstractFFTs.Plan ? finalize : CUDA.unsafe_free!, buffer)
    end
    length(failures) == 1 && throw(only(failures))
    isempty(failures) || throw(failures)
    return nothing
end

function close_pruned_execution!(execution, point_table, buffers...)
    execution.released && return nothing
    CUDA.context!(execution.fft.context) do
        execution.released = true
        release_pruned_resources!(buffers...; execution.fft, execution.native_module, point_table)
    end
    return nothing
end

function Base.close(execution::PrunedHighOrderExecution)
    return close_pruned_execution!(execution, execution.point_table, execution.metadata,
        execution.zero_tiles, execution.image_to_fft, execution.image_to_mask)
end

function check_pruned_execution(execution)
    execution.released && error("Experimental pruned execution was released")
    CUDA.context() == execution.fft.context || throw(ArgumentError("pruned execution used on the wrong CUDA context"))
    return nothing
end

function pruned_zero_intervals(plan)
    dims = size(first(plan.data.us))
    bounds = map(1:3) do d
        present = falses(dims[d])
        present[Array(plan.index_map[d])] .= true
        gap = findall(!,present)
        isempty(gap) && return (0,0)
        all(diff(gap) .== 1) || throw(ArgumentError("pruned FFT requires one padding interval per axis"))
        return (first(gap)-1,last(gap))
    end
    return Tuple(first.(bounds)),Tuple(last.(bounds))
end

function kernel_pruned_image_maps!(image_to_fft,image_to_mask,index_map,mask_idx,dims,fft_dims)
    i = (blockIdx().x-1)*blockDim().x+threadIdx().x
    if i <= length(image_to_fft)
        a = mod(i-1,dims[1])+1
        b = mod(div(i-1,dims[1]),dims[2])+1
        c = div(i-1,dims[1]*dims[2])+1
        @inbounds image_to_fft[i] = index_map[1][a]+fft_dims[1]*((index_map[2][b]-1)+fft_dims[2]*(index_map[3][c]-1))
    end
    if i <= length(mask_idx)
        @inbounds image_to_mask[mask_idx[i]] = i
    end
    return nothing
end

function kernel_pruned_coefficients!(out,ids,origins,windows,nt,dims)
    i = (blockIdx().x-1)*blockDim().x+threadIdx().x-1
    if i < length(out)
        entry = div(i,12)+1
        axis,cell = div(mod(i,12),4),mod(i,4)
        @inbounds bits,p = UInt32(origins[entry]),ids[entry]
        a = mod(Int32((bits>>(4axis))&15)+cell-3,dims[axis+1])+1
        @inbounds out[i+1] = 1 <= a <= 6 ? windows[p+nt*(a-1+6axis)] : 0f0
    end
    return nothing
end

function pruned_output_origins(cpu_starts, dims, ids, chunks)
    tiles = cld.(dims,4)
    origins = Vector{UInt16}(undef,length(ids))
    for chunk in axes(chunks,1)
        tile = chunks[chunk,3]-1
        origin = (mod(tile,tiles[1])*4+1,mod(div(tile,tiles[1]),tiles[2])*4+1,div(tile,tiles[1]*tiles[2])*4+1)
        for entry in chunks[chunk,1]:chunks[chunk,2]
            p = ids[entry]
            delta = ntuple(3) do d
                v = origin[d]+3-cpu_starts[p,d]
                v = v < -2 ? v+dims[d] : (v > 6 ? v-dims[d] : v)
                -2 <= v <= 6 || throw(ArgumentError("native output origin exceeds its 4-bit encoding"))
                v+2
            end
            origins[entry] = UInt16(delta[1] | (delta[2]<<4) | (delta[3]<<8))
        end
    end
    return origins
end

# A six-cell stencil spans two full-width tiles, or three when it starts
# on the last cell of a tile. The fourth value encodes the first tile's origin.
@inline function pruned_axis_tiles(start, n, tiles)
    0 <= start <= n+1 || throw(ArgumentError("pruned window start outside the periodic grid"))
    cell = Int(start)-3
    cell = ifelse(cell < 0, cell+n, cell)
    i = cell >>> 2
    j = ifelse(i+1 < tiles, i+1, 0)
    k = ifelse(j+1 < tiles, j+1, 0)
    return i, j, k, 3-(cell & 3)
end

@inline function pruned_point!(cursor, ids, origins, tile, p, origin)
    @inbounds entry = cursor[tile] += Int32(1)
    if !isnothing(ids)
        @inbounds ids[entry] = p % Int32
        @inbounds origins[entry] = origin % UInt16
    end
    return nothing
end

@inline function pruned_row!(cursor, ids, origins, x, base, p, origin)
    pruned_point!(cursor, ids, origins, base+x[1], p, origin)
    pruned_point!(cursor, ids, origins, base+x[2], p, origin+4)
    x[4] == 0 && pruned_point!(cursor, ids, origins, base+x[3], p, origin+8)
    return nothing
end

@inline function pruned_slab!(cursor, ids, origins, x, y, nx, base, p, origin)
    pruned_row!(cursor, ids, origins, x, base+nx*y[1], p, origin)
    pruned_row!(cursor, ids, origins, x, base+nx*y[2], p, origin+(4<<4))
    y[4] == 0 && pruned_row!(cursor, ids, origins, x, base+nx*y[3], p, origin+(8<<4))
    return nothing
end

function pruned_point_pass!(cursor, ids, origins, starts, dims, tiles)
    nx, nxy = tiles[1], tiles[1]*tiles[2]
    @inbounds for p in axes(starts,1)
        x = pruned_axis_tiles(starts[p,1], dims[1], tiles[1])
        y = pruned_axis_tiles(starts[p,2], dims[2], tiles[2])
        z = pruned_axis_tiles(starts[p,3], dims[3], tiles[3])
        origin = x[4] | (y[4]<<4) | (z[4]<<8)
        pruned_slab!(cursor, ids, origins, x, y, nx, 1+nxy*z[1], p, origin)
        pruned_slab!(cursor, ids, origins, x, y, nx, 1+nxy*z[2], p, origin+(4<<8))
        z[4] == 0 && pruned_slab!(cursor, ids, origins, x, y, nx, 1+nxy*z[3], p, origin+(8<<8))
    end
    return nothing
end

function pruned_output_point_lists(starts::Matrix{Int32}, dims::NTuple{3,Int})
    size(starts,2) == 3 || throw(DimensionMismatch("expected three window starts per point"))
    if !all(n -> n >= 12 && n % 4 == 0, dims)
        ids, chunks = output_point_lists(starts, dims, 3)
        return ids, chunks, pruned_output_origins(starts, dims, ids, chunks)
    end
    tiles = dims .÷ 4
    prod(Int128, tiles) <= typemax(Int32) || throw(ArgumentError("pruned tile indices exceed Int32"))
    size(starts,1) <= typemax(Int32)÷27 || throw(ArgumentError("pruned point-list indices exceed Int32"))
    cursor = zeros(Int32, prod(tiles))
    pruned_point_pass!(cursor, nothing, nothing, starts, dims, tiles)

    # Turn the counts into write offsets, preserving point order within each tile.
    entries = nchunks = 0
    @inbounds for tile in eachindex(cursor)
        count = Int(cursor[tile])
        cursor[tile] = entries
        entries += count
        nchunks += cld(count,256)
    end
    chunks = Matrix{Int32}(undef, nchunks, 4)
    chunk = 0
    @inbounds for tile in eachindex(cursor)
        offset = Int(cursor[tile])
        stop = tile == length(cursor) ? entries : Int(cursor[tile+1])
        for first in offset+1:256:stop
            chunk += 1
            chunks[chunk,1] = first
            chunks[chunk,2] = min(first+255,stop)
            chunks[chunk,3] = tile
            chunks[chunk,4] = stop-offset <= 256
        end
    end
    ids = Vector{Int32}(undef, entries)
    origins = Vector{UInt16}(undef, entries)
    pruned_point_pass!(cursor, ids, origins, starts, dims, tiles)
    return ids, chunks, origins
end

function pruned_batched_plan(plan,starts,windows,ids,chunks,mask_idx,grid_size,options,::Val{B};
    point_ids=nothing, origins=nothing) where {B}
    dims = size(first(plan.data.us))
    nt,nf = size(starts,1),prod(dims)
    nf*B < typemax(Int32) && nt*B < typemax(Int32) || throw(ArgumentError("native pruned indices exceed Int32"))
    18nt <= typemax(Int32) || throw(ArgumentError("native pruned window indices exceed Int32"))
    cooperative = get(options,:gather,:native) === :cooperative
    if cooperative
        B == 4 || throw(ArgumentError("cooperative gather requires a four-coil batch"))
        validate_pruned_point_table(plan,dims,nt)
        length(first(plan.points)) == nt || throw(DimensionMismatch("cooperative gather point count changed"))
    end
    cache_bytes = 12length(ids)*sizeof(Float32)
    cached = cache_bytes <= get(options,:coefficient_cache_bytes,0)
    fused = get(options, :schedule, nothing) === :coil_rank_batched
    if fused
        B == 4 && !cooperative || throw(ArgumentError("coil_rank_batched requires four coils and native gather"))
        cached || throw(ArgumentError("coil_rank_batched requires coefficient_cache_bytes >= $cache_bytes per GPU"))
    end
    !cached || 12length(ids) <= typemax(Int32) || throw(ArgumentError("native pruned coefficient indices exceed Int32"))
    if fused || ((cached || cooperative) && H.local_channel_storage(options))
        reusable = coalesce(CUDA.cached_memory() - CUDA.used_memory(), 0)
        table_bytes = (cached ? cache_bytes : 0) + (cooperative ? 80nt : 0)
        table_bytes <= CUDA.free_memory() + reusable ||
            throw(ArgumentError("insufficient device memory for the requested interpolation tables"))
    end
    tiles = cld.(dims,4)
    if isnothing(origins)
        cpu_starts = starts isa CuMatrix ? Array(starts) : starts
        origins = pruned_output_origins(cpu_starts, dims, ids, chunks)
    elseif length(origins) != length(ids)
        throw(DimensionMismatch("expected one stencil origin per point-list entry"))
    end
    needed = trues(prod(tiles))
    for i in axes(chunks,1)
        chunks[i,4] == 1 && (needed[chunks[i,3]] = false)
    end
    metadata = image_to_fft = image_to_mask = fft = native_module = zero_tiles = point_table = nothing
    try
        if cached
            gpu_origins = owned_ids = nothing
            coefficients_ready = false
            try
                gpu_origins = CuArray(origins)
                # The workspace normally supplies its own point IDs for the spread kernel.
                isnothing(point_ids) && (point_ids = owned_ids = CuArray(ids))
                metadata = CuArray{Float32}(undef,12length(ids))
                @cuda threads=256 blocks=cld(length(metadata),256) kernel_pruned_coefficients!(
                    metadata,point_ids,gpu_origins,windows,nt,dims)
                coefficients_ready = true
            finally
                release_pruned_resources!(gpu_origins, owned_ids; setup_failed=!coefficients_ready)
            end
        else
            metadata = CuArray(origins)
        end
        image_to_fft = CUDA.zeros(Int32,prod(grid_size))
        image_to_mask = CUDA.zeros(Int32,prod(grid_size))
        @cuda threads=256 blocks=cld(prod(grid_size),256) kernel_pruned_image_maps!(
            image_to_fft,image_to_mask,plan.index_map,mask_idx,grid_size,dims)
        left,right = pruned_zero_intervals(plan)
        fft = PrunedFFTPlan(plan.data.buffer,options.vkfft_library,left,right)
        native_module = CD.CuModule(read(options.native_ptx,String))
        if fused
            gather = CD.CuFunction(native_module, "native_gather_u9_4_q")
            spread = CD.CuFunction(native_module, "native_spread_coeffs_4_q")
        else
            gather = CD.CuFunction(native_module,cooperative ? "native_gather4_batch" : "native_gather_u9_$B")
            spread = CD.CuFunction(native_module,cached ? "native_spread_coeffs_$B" : "native_spread_$B")
        end
        zero_tiles = CuArray(Int32.(findall(needed)))
        # Unsorted plan points are in sample order. Only the native scatter uses the block permutation.
        cooperative && (point_table = rank_point_table(plan,dims,nt))
        execution = PrunedHighOrderExecution(fft,native_module,gather,spread,point_table,metadata,
            zero_tiles,image_to_fft,image_to_mask,cached ? cache_bytes : 0,fused,false)
        data = BatchedFFTData{3,B,typeof(plan.data.ks),typeof(plan.data.us),typeof(plan.data.buffer),PrunedFFTTransform,PrunedFFTTransform}(
            plan.data.ks,plan.data.us,plan.data.buffer,PrunedFFTTransform(fft,-1),PrunedFFTTransform(fft,1))
        transformed = NonuniformFFTs.PlanNUFFT(plan.kernels,plan.backend,plan.kernel_evalmode,plan.σ,
            plan.points_ref,data,plan.blocks,plan.fftshift,plan.index_map,plan.timer,plan.synchronise,
            plan.point_transform_fold,plan.cpu_use_atomics)
        return transformed,execution
    catch
        release_pruned_resources!(metadata, zero_tiles, image_to_fft, image_to_mask;
            fft, native_module, point_table, setup_failed=true)
        rethrow()
    end
end

function kernel_pruned_pad!(buffer,x,basis,r,csm,c0,image_to_fft,image_to_mask,beta,nf,C,::Val{B}) where {B}
    i = (blockIdx().x-1)*blockDim().x+threadIdx().x
    if i <= length(image_to_fft)
        @inbounds j,v = image_to_fft[i],image_to_mask[i]
        for coil in 1:B
            @inbounds buffer[j+nf*(coil-1)] = v > 0 && coil+c0 <= C ?
                x[v]*conj(basis[v,r])*csm[v,coil+c0]*beta[v] : zero(ComplexF32)
        end
    end
    return nothing
end

function pad_batch!(workspace::BatchedHighOrderNormalWorkspace{B},x,r,c0,execution::PrunedHighOrderExecution) where {B}
    check_pruned_execution(execution)
    nf = length(workspace.plan.data.buffer) ÷ B
    @cuda threads=256 blocks=cld(length(execution.image_to_fft),256) kernel_pruned_pad!(
        workspace.plan.data.buffer,x,workspace.basis,r,workspace.csm,c0,
        execution.image_to_fft,execution.image_to_mask,workspace.deconvolution,nf,size(workspace.csm,2),Val(B))
    return nothing
end

function kernel_native_accumulate!(channel,samples,q,r,nt)
    i = (blockIdx().x-1)*blockDim().x+threadIdx().x
    if i <= length(channel)
        t = mod(i-1,nt)+1
        @inbounds channel[i] += samples[i]*q[t,r]
    end
    return nothing
end

function gather_batch!(workspace::BatchedHighOrderNormalWorkspace{B},r,execution::PrunedHighOrderExecution) where {B}
    check_pruned_execution(execution)
    p = workspace.plan
    nx,ny,nz = size(first(p.data.us))
    nt,nf = size(workspace.q,1),nx*ny*nz
    prefactor = Float32(p.prefactor)
    table = execution.point_table
    if execution.fused
        types = Tuple{CD.CuPtr{ComplexF32},CD.CuPtr{ComplexF32},CD.CuPtr{Int32},CD.CuPtr{Float32},CD.CuPtr{Int32},
            Int32,Int32,Int32,Int32,Int32,Float32,CD.CuPtr{ComplexF32}}
        CD.cudacall(execution.gather,types,workspace.channel,p.data.buffer,workspace.starts,
            workspace.windows,workspace.permutation,Int32(nx),Int32(ny),Int32(nz),Int32(nt),Int32(nf),
            prefactor,pointer(workspace.q,1+nt*(r-1));
            threads=128,blocks=cld(nt*8,128),stream=CUDA.stream())
        return nothing
    elseif isnothing(table)
        types = Tuple{CD.CuPtr{ComplexF32},CD.CuPtr{ComplexF32},CD.CuPtr{Int32},CD.CuPtr{Float32},CD.CuPtr{Int32},
            Int32,Int32,Int32,Int32,Int32,Float32}
        CD.cudacall(execution.gather,types,workspace.samples,p.data.buffer,workspace.starts,
            workspace.windows,workspace.permutation,Int32(nx),Int32(ny),Int32(nz),Int32(nt),Int32(nf),prefactor;
            threads=128,blocks=cld(nt*8,128),stream=CUDA.stream())
    else
        types = Tuple{RankGridArgs.parameters...,Float32,Int32}
        CD.cudacall(execution.gather,types,workspace.samples,p.data.buffer,table.records,table.tiles,
            Int32(nx),Int32(ny),Int32(nz),prefactor,Int32(nt);
            threads=256,blocks=(length(table.tiles),B),stream=CUDA.stream())
    end
    @cuda threads=256 blocks=cld(nt*B,256) kernel_native_accumulate!(workspace.channel,workspace.samples,workspace.q,r,nt)
    return nothing
end

function kernel_pruned_clear!(buffer,tiles,dims,nf,::Val{B}) where {B}
    i = (blockIdx().x-1)*blockDim().x+threadIdx().x-1
    if i < length(tiles)*64*B
        cell,coil,entry = mod(i,64),mod(div(i,64),B),div(i,64B)+1
        @inbounds tile = tiles[entry]-1
        tx,ty = cld(dims[1],4),cld(dims[2],4)
        x = mod(tile,tx)*4+mod(cell,4)
        y = mod(div(tile,tx),ty)*4+mod(div(cell,4),4)
        z = div(tile,tx*ty)*4+div(cell,16)
        if x < dims[1] && y < dims[2] && z < dims[3]
            @inbounds buffer[x+dims[1]*(y+dims[2]*z)+1+nf*coil] = zero(ComplexF32)
        end
    end
    return nothing
end

function spread_batch!(workspace::BatchedHighOrderNormalWorkspace{B}, execution::PrunedHighOrderExecution,
    r, ::Val{Weighted},
) where {B,Weighted}
    check_pruned_execution(execution)
    p = workspace.plan
    nx,ny,nz = size(first(p.data.us))
    nt,nf,nc = size(workspace.q,1),nx*ny*nz,size(workspace.chunks,1)
    if !isempty(execution.zero_tiles)
        @cuda threads=256 blocks=cld(length(execution.zero_tiles)*64B,256) kernel_pruned_clear!(
            p.data.buffer,execution.zero_tiles,(nx,ny,nz),nf,Val(B))
    end
    if execution.fused
        types = Tuple{CD.CuPtr{ComplexF32},CD.CuPtr{ComplexF32},CD.CuPtr{Int32},CD.CuPtr{Int32},
            CD.CuPtr{Float32},CD.CuPtr{Int32},Int32,Int32,Int32,Int32,Int32,Int32,
            CD.CuPtr{ComplexF32},CD.CuPtr{Float32},Int32}
        CD.cudacall(execution.spread,types,p.data.buffer,workspace.channel,workspace.point_ids,workspace.chunks,
            execution.metadata,workspace.permutation,Int32(nc),Int32(nx),Int32(ny),Int32(nz),Int32(nt),Int32(nf),
            pointer(workspace.q,1+nt*(r-1)),workspace.weights2,Int32(Weighted);
            threads=64,blocks=nc,shmem=(12+2B)*32*sizeof(Float32),stream=CUDA.stream())
        return nothing
    end
    types = Tuple{CD.CuPtr{ComplexF32},CD.CuPtr{ComplexF32},CD.CuPtr{Int32},CD.CuPtr{Int32},
        CD.CuPtr{eltype(execution.metadata)},CD.CuPtr{Float32},CD.CuPtr{Int32},Int32,Int32,Int32,Int32,Int32,Int32}
    fields = execution.coefficient_cache_bytes > 0 ? 12+2B : 20+2B
    CD.cudacall(execution.spread,types,p.data.buffer,workspace.samples,workspace.point_ids,workspace.chunks,
        execution.metadata,workspace.windows,workspace.permutation,Int32(nc),Int32(nx),Int32(ny),Int32(nz),Int32(nt),Int32(nf);
        threads=64,blocks=nc,shmem=fields*32*sizeof(Float32),stream=CUDA.stream())
    return nothing
end

function check_rank_batch(workspace, c0, modes)
    fuses_temporal(workspace.execution) || throw(ArgumentError("expected a coil_rank_batched workspace"))
    checkbounds(workspace.csm, :, c0+1:c0+4)
    checkbounds(workspace.q, :, modes)
    return nothing
end

# c0 is the zero-based offset in the local sensitivity maps. The caller combines
# partial ADC signals between the two calls so that all cross-mode terms survive.
function H.rank_batch_forward!(workspace::BatchedHighOrderNormalWorkspace{4,3}, x, c0, modes)
    check_rank_batch(workspace, c0, modes)
    return forward_batch!(workspace, x, c0, modes)
end

function H.rank_batch_adjoint!(out, workspace::BatchedHighOrderNormalWorkspace{4,3}, c0, modes,
    weighted::Bool,
)
    check_rank_batch(workspace, c0, modes)
    return adjoint_batch!(out, workspace, c0, Val(weighted), modes)
end
