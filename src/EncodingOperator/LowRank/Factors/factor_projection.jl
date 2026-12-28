function projection_host(a)
    if a isa CuArray
        return CUDA.device!(CUDA.device(a)) do
            Array(a)
        end
    end
    return Array(a)
end

function projection_input(P, ids)
    if P isa CuArray
        return CUDA.device!(CUDA.device(P)) do
            Array(@view P[ids, :])
        end
    end
    return Matrix(@view P[ids, :])
end

function release_projection_storage!(S)
    if S isa CuArray
        CUDA.device!(CUDA.device(S)) do
            CUDA.unsafe_free!(S)
        end
    elseif hasproperty(S, :payload) && hasproperty(S, :scales)
        if S.payload isa CuArray
            CUDA.device!(CUDA.device(S.payload)) do
                CUDA.unsafe_free!(S.payload)
                CUDA.unsafe_free!(S.scales)
            end
        end
    end
    return nothing
end

function allocate_projection_storage(nv, rank, storage, arrayType)
    if storage === :dense
        return arrayType === CuArray ? CuArray{ComplexF32}(undef, nv, rank) : Matrix{ComplexF32}(undef, nv, rank)
    end
    return _packed_spatial_allocate(Float32, nv, rank, arrayType)
end

function projection_write!(target, tile, ids, storage, primary_gpu, assembly_lock)
    function write_tile()
        if storage === :packed24
            _packed_spatial_copy_tile!(target, tile, first(ids))
        elseif tile isa Matrix
            # A remote worker reuses a full host tile, including for a short
            # final block. Copy contiguous columns without indexing GPU scalars.
            copy_projection_rows!(target, tile, length(ids), first(ids))
        else
            copyto!(@view(target[ids, :]), tile)
        end
        return nothing
    end
    if isnothing(primary_gpu)
        write_tile()
    else
        lock(assembly_lock) do
            CUDA.device!(primary_gpu) do
                write_tile()
                # Host staging belongs to a worker and is reused immediately.
                # Complete its H2D copy before allowing that worker to proceed.
                CUDA.synchronize()
            end
        end
    end
    return nothing
end

function projection_worker!(target, P, Acal, co, shard, gpu, plan,
    assembly_lock, worker_hook, check_budget, reuse_dense_workspace,
)
    function project_shard()
        prototype = isnothing(gpu) ? Matrix{Float64}(undef, 0, size(P, 2)) :
            CuArray{Float64}(undef, 0, size(P, 2))
        workspace = nothing
        local_packed = nothing
        try
            isnothing(check_budget) || check_budget()
            workspace = projection_workspace(prototype, Acal, co, plan.chunk_size)
            isnothing(worker_hook) || worker_hook(gpu, shard)
            primary_gpu = plan.assembly === :primary_gpu ? first(plan.gpus) : nothing
            direct_primary = !isnothing(gpu) && gpu == primary_gpu
            reuse_host_input = reuse_dense_workspace && plan.storage === :dense && !(P isa CuArray)
            use_host_staging = reuse_host_input && !isnothing(gpu)
            host_features = use_host_staging ? Matrix{Float64}(undef, plan.chunk_size, size(P, 2)) : nothing
            host_tile = use_host_staging && !direct_primary ?
                Matrix{ComplexF32}(undef, plan.chunk_size, size(co, 2)) : nothing
            for start_voxel in first(shard):plan.chunk_size:last(shard)
                isnothing(check_budget) || check_budget()
                ids = start_voxel:min(start_voxel+plan.chunk_size-1, last(shard))
                same_input_device = !isnothing(gpu) && P isa CuArray && CUDA.device(P) == CUDA.device()
                input = same_input_device || reuse_host_input ?
                    view(P, ids, :) : projection_input(P, ids)
                tile = project_tile!(workspace, input; host_features)
                if plan.storage === :dense
                    transfer_tile = if !isnothing(host_tile)
                        copy_projection_rows!(host_tile, workspace.tile, length(ids))
                        host_tile
                    elseif direct_primary || (reuse_dense_workspace && isnothing(gpu))
                        tile
                    else
                        Array(tile)
                    end
                    projection_write!(target, transfer_tile, ids, :dense, primary_gpu, assembly_lock)
                elseif direct_primary
                    # Submit writes to the shared target under the same lock as remote copies.
                    lock(assembly_lock) do
                        _packed_spatial_encode_tile!(target, tile, start_voxel)
                    end
                else
                    local_packed = _packed_spatial_allocate(Float32, length(ids), size(co, 2),
                        isnothing(gpu) ? Array : CuArray)
                    _packed_spatial_encode_tile!(local_packed, tile, 1)
                    transfer_packed = _packed_spatial_to_backend(local_packed, Array)
                    projection_write!(target, transfer_packed, ids, :packed24, primary_gpu, assembly_lock)
                    release_projection_storage!(local_packed)
                    local_packed = nothing
                end
            end
            isnothing(check_budget) || check_budget()
        finally
            try
                isnothing(gpu) || CUDA.synchronize()
            finally
                isnothing(local_packed) || release_projection_storage!(local_packed)
                isnothing(workspace) || release_projection_workspace!(workspace)
                prototype isa CuArray && CUDA.unsafe_free!(prototype)
            end
        end
        return nothing
    end
    if isnothing(gpu)
        project_shard()
    else
        # CUDA's active device belongs to each task. Establish and restore it
        # explicitly for every worker, including a task that throws.
        CUDA.device!(gpu) do
            project_shard()
        end
    end
    return nothing
end

"""
    project_factors(gpus; storage=:dense, kwargs...)

Return a function `project(P, Acal, co; chunk_size, memory_budget_bytes)`
that uses the supplied GPU IDs and storage options.
"""
function project_factors(
    gpus :: AbstractVector{<:Integer};
    kwargs...,
    )
    ids = Int.(collect(gpus))
    return (P, Acal, co; chunk_size, memory_budget_bytes) ->
        project_factors(P, Acal, co; gpus=ids, chunk_size, memory_budget_bytes, kwargs...)
end

"""
    project_factors(P, Acal, co; gpus=Int[], storage=:dense, assembly=:auto, ...)

Compute one factor of the phase matrix `H ≈ Q * S'` in row tiles.

For the spatial factor, `P` is `[nVox, nFeatures]`, `Acal` is `[nCal, nFeatures]`
and `co` is `[nCal, rank]`. Since `H` uses the adjoint of `S`, the spatial
projection uses the negative phase.

    S = cis.(-2π .* (P * transpose(Acal))) * co    # [nVox, rank]

For the temporal factor, Weighted CUR passes `A`, `-Pj` and `L` to
restore the positive phase. The ADC rows follow readout order.

    Q = cis.(2π .* (A * transpose(Pj))) * L       # [nSam*nDyn, rank]

Return `(; S, spatial_block, diagnostics)`. The `S` field holds the projected
factor in both cases. The caller owns its dense `ComplexF32` or `:packed24`
storage. `spatial_block(ids)` reads the rows back to the host, decoding
packed values as needed.

An empty GPU list selects the CPU. With `assembly=:auto`, the first GPU
holds the result if its budget covers the factor, calibration and scratch
space. Otherwise the workers assemble the factor on the host. Shards and
tiles start on 32-row scale block boundaries. When memory permits, remote
GPUs send whole packed shards to the first GPU via pinned host memory.
With `resident_shards=true` and host assembly, each GPU can accumulate
its rounded factor rows before copying them back, one column at a time.
"""
function project_factors(
    P,
    Acal,
    co;
    gpus                  :: AbstractVector{<:Integer} = Int[],
    storage               :: Symbol = :dense,
    chunk_size            :: Int    = 4096,
    memory_budget_bytes   :: Int    = typemax(Int),
    memory_fraction       :: Real   = 0.7,
    primary_memory_bytes            = nothing,
    device_memory_bytes             = nothing,
    assembly              :: Symbol = :auto,
    worker_hook                     = nothing,
    check_budget                    = nothing,
    reuse_dense_workspace :: Bool   = false,
    pipeline_packed       :: Bool   = false,
    resident_shards       :: Bool   = false,
    )
    size(P, 2) == size(Acal, 2) && size(Acal, 1) == size(co, 1) ||
        throw(DimensionMismatch("spatial projection feature/calibration dimensions"))
    size(P, 1) > 0 && size(co, 2) > 0 || throw(ArgumentError("spatial projection requires voxels and rank"))
    ids = Int.(collect(gpus))
    allunique(ids) && all(>=(0), ids) ||
        throw(ArgumentError("projection GPU IDs must be distinct and nonnegative"))
    isempty(ids) || CUDA.functional() || throw(ArgumentError("CUDA projection requires a functional device"))
    cuda_used = !isempty(ids) || P isa CuArray || Acal isa CuArray || co isa CuArray
    caller_device = cuda_used ? CUDA.device() : nothing
    target = nothing
    completed = false
    try
        isnothing(check_budget) || check_budget()
        on_device(a, gpu) = a isa CuArray && CUDA.device(a) == CUDA.CuDevice(gpu)
        plan = projection_plan(size(P, 1), size(P, 2), size(Acal, 1), size(co, 2), ids;
            storage, chunk_size, memory_budget_bytes, memory_fraction,
            primary_memory_bytes, device_memory_bytes, assembly,
            input_element_bytes=isbitstype(eltype(P)) ? sizeof(eltype(P)) : 0,
            input_on_primary=!isempty(ids) && on_device(P, first(ids)))
        needs_host(a) = isempty(plan.gpus) || any(gpu -> !on_device(a, gpu), plan.gpus)
        host_Acal = needs_host(Acal) ? convert(Matrix{Float64}, projection_host(Acal)) : nothing
        host_co = needs_host(co) ? convert(Matrix{ComplexF64}, projection_host(co)) : nothing
        primary_gpu = plan.assembly === :primary_gpu ? first(plan.gpus) : nothing
        target = isnothing(primary_gpu) ? allocate_projection_storage(size(P, 1), size(co, 2), storage, Array) :
            CUDA.device!(primary_gpu) do
                allocate_projection_storage(size(P, 1), size(co, 2), storage, CuArray)
            end
        assembly_lock = ReentrantLock()
        full_shards = false
        if isempty(plan.gpus)
            projection_worker!(target, P, host_Acal, host_co, only(plan.shards), nothing,
                plan, assembly_lock, worker_hook, check_budget, reuse_dense_workspace)
        elseif plan.full_shards
            calibrations = [on_device(Acal, gpu) ? Acal : host_Acal for gpu in plan.gpus]
            coefficients = [on_device(co, gpu) ? co : host_co for gpu in plan.gpus]
            full_shards = project_full_shards!(target, P, calibrations, coefficients, plan, worker_hook, check_budget)
        end
        host_inputs = !isnothing(host_Acal) && !isnothing(host_co)
        resident = resident_shards && host_inputs ? _weighted_cur_shard_plan(plan, P, size(co, 2)) : nothing
        if !isnothing(resident)
            @sync for (gpu, shard) in zip(plan.gpus, plan.shards)
                Threads.@spawn project_full_shard!(target, projection_input(P, shard), P,
                    host_Acal, host_co, shard, gpu, resident, worker_hook, check_budget)
            end
        end
        segments = isnothing(resident) && pipeline_packed && host_inputs ?
            _weighted_cur_segment_plan(plan, P, size(co, 2)) : nothing
        staged = !isnothing(segments) && _weighted_cur_segments!(target, P, host_Acal, host_co,
            segments, worker_hook, check_budget)
        allocation = staged ? segments : something(resident, plan)
        if !isempty(plan.gpus) && !full_shards && !staged && isnothing(resident)
            # @sync waits for every worker even when one fails, before the
            # coordinator releases the shared target or restores its device.
            @sync for (gpu, shard) in zip(plan.gpus, plan.shards)
                let worker_Acal=on_device(Acal, gpu) ? Acal : host_Acal,
                    worker_co=on_device(co, gpu) ? co : host_co,
                    worker_gpu=gpu, worker_shard=shard
                    Threads.@spawn projection_worker!(target, P, worker_Acal, worker_co,
                        worker_shard, worker_gpu, plan, assembly_lock, worker_hook, check_budget,
                        reuse_dense_workspace)
                end
            end
        end
        function spatial_block(sites)
            read_block() = storage === :dense ? Array(target[sites, :]) :
                Array(_packed_spatial_block(target, sites))
            return isnothing(primary_gpu) ? read_block() : CUDA.device!(read_block, primary_gpu)
        end
        completed = true
        return (; S=target, spatial_block, diagnostics=(;
            storage, element_type=:ComplexF32, projection_backend=isempty(plan.gpus) ? :cpu : :cuda,
            assembly=staged ? :host_segments : allocation.assembly, full_shards,
            shard_resident=!isnothing(resident), residency=isnothing(primary_gpu) ? :host : :gpu,
            primary_gpu, gpus=plan.gpus, shard_ranges=plan.shards,
            bytes=plan.output_bytes, scratch_rows=plan.chunk_size,
            device_available_bytes=plan.device_available_bytes,
            device_budget_bytes=plan.device_budget_bytes,
            primary_budget_bytes=plan.primary_budget_bytes,
            host_peak_estimate=allocation.host_peak_estimate,
            primary_peak_estimate=allocation.primary_peak_estimate,
            full_host_factor=plan.assembly === :host_tiled,
            worker_count=length(plan.shards)))
    finally
        # Only a successful return transfers ownership of the target to the caller.
        if !completed && !isnothing(target)
            if hasproperty(target, :payload)
                target.payload isa CuArray ? CUDA.device!(CUDA.device(target.payload)) do
                    release_projection_storage!(target)
                end : release_projection_storage!(target)
            elseif target isa CuArray
                CUDA.device!(CUDA.device(target)) do
                    release_projection_storage!(target)
                end
            end
        end
        isnothing(caller_device) || CUDA.device!(caller_device)
    end
end

"""Stream physical spatial projection into uniform frozen 24+24-bit storage."""
function _dual_region_packed_spatial(P, Acal, co; chunk_size::Int, memory_budget_bytes::Int)
    chunk_size > 0 || throw(ArgumentError("packed projection chunk size must be positive"))
    nv, rank = size(P, 1), size(co, 2)
    required = 6BigInt(nv)*rank + 4BigInt(cld(nv, 32))*rank
    required <= memory_budget_bytes || throw(ArgumentError("packed spatial factor exceeds memory budget"))
    # Whole 32-row scale blocks must be quantized together across tile borders.
    requested_rows = min(nv, max(32, fld(chunk_size, 32)*32))
    # Include the encoded device tile and its scales even for a one-row tail.
    per_row = 8size(P, 2)+24size(Acal, 1)+34rank
    fixed = 8BigInt(length(Acal))+16BigInt(length(co))
    available = BigInt(memory_budget_bytes)-required-fixed
    bounded_rows = Int(min(requested_rows, max(0, fld(available, max(per_row, 1)))))
    tile_rows = bounded_rows >= nv ? nv : fld(bounded_rows, 32)*32
    tile_rows > 0 || throw(ArgumentError("packed spatial projection workspace exceeds memory budget"))
    S = _packed_spatial_allocate(Float32, nv, rank, Array)
    workspace = projection_workspace(P, Acal, co, tile_rows)
    try
        for first_voxel in 1:tile_rows:nv
            rows = first_voxel:min(first_voxel+tile_rows-1, nv)
            tile = project_tile!(workspace, @view P[rows, :])
            if P isa CuArray
                encoded = _packed_spatial_allocate(Float32, length(rows), rank, CuArray)
                try
                    _packed_spatial_encode_tile!(encoded, tile, 1)
                    _packed_spatial_copy_tile!(S, encoded, first_voxel)
                finally
                    _packed_spatial_release!(encoded)
                end
            else
                _packed_spatial_encode_tile!(S, tile, first_voxel)
            end
        end
    finally
        release_projection_workspace!(workspace)
    end
    return (; S, spatial_block=ids -> _packed_spatial_block(S, ids), diagnostics=(;
        storage=:packed24, element_type=:ComplexF32, bytes=Int(required),
        component_bits=24, scale_block=32, tile_rows,
        projection_backend=P isa CuArray ? :cuda : :cpu))
end

const _dual_region_parallel_spatial = project_factors
