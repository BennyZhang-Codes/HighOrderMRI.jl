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

# Stage several complete projection tiles per transfer. The last segment of
# each shard ends on a scale boundary except for the true global tail.
function _weighted_cur_segment_plan(plan, P, rank)
    plan.storage === :packed24 && plan.assembly === :host_tiled &&
        P isa Matrix{Float32} && !isempty(plan.gpus) || return nothing
    chunk = plan.chunk_size
    rows = min(maximum(length, plan.shards), 256chunk)
    # Both slots, the host master and a resident feature shard must fit.
    slot_bytes = _dual_region_projection_storage_bytes(rows, rank, :packed24)
    host = plan.host_peak_estimate + 2BigInt(slot_bytes)*length(plan.gpus)
    device = plan.primary_peak_estimate + 2BigInt(slot_bytes) +
        BigInt(maximum(length, plan.shards))*sizeof(eltype(P))*size(P, 2)
    host <= plan.host_budget_bytes && device <= minimum(plan.device_budget_bytes) || return nothing
    return merge(plan, (; segment_rows=rows, host_peak_estimate=Int(host), primary_peak_estimate=Int(device)))
end

function _weighted_cur_segment_worker!(target, P, Acal, co, shard, gpu, plan, slots, worker_hook, check_budget)
    CUDA.device!(gpu) do
        down = CUDA.CuStream()
        device = PackedSpatialBasis[]
        features = scratch = nothing
        rank = size(co, 2)
        try
            isnothing(check_budget) || check_budget()
            features = CuMatrix{Float32}(undef, length(shard), size(P, 2))
            for j in axes(P, 2)
                copyto!(features, (j-1)*length(shard)+1, P, (j-1)*size(P, 1)+first(shard), length(shard))
            end
            scratch = _dual_region_projection_workspace(features, Acal, co, plan.chunk_size)
            isnothing(worker_hook) || worker_hook(gpu, shard)
            ready = CUDA.CuEvent()
            copied = (CUDA.CuEvent(), CUDA.CuEvent())
            for (step, lo) in enumerate(1:plan.segment_rows:length(shard))
                i = mod1(step, 2)
                stop = min(lo+plan.segment_rows-1, length(shard))
                n = stop-lo+1
                # A short final segment needs its own column stride. The previous
                # transfer for this slot was drained in the preceding iteration.
                if i > length(device) || size(device[i], 1) != n
                    i <= length(device) && _packed_spatial_release!(popat!(device, i))
                    insert!(device, i, _packed_spatial_allocate(Float32, n, rank, CuArray))
                end
                packed = device[i]
                for j in lo:plan.chunk_size:stop
                    isnothing(check_budget) || check_budget()
                    rows = j:min(j+plan.chunk_size-1, stop)
                    tile = _dual_region_project_tile!(scratch, view(features, rows, :))
                    _packed_spatial_encode_tile!(packed, tile, j-lo+1)
                end
                CUDA.record(ready, CUDA.stream())
                CUDA.wait(ready, down)
                for (dst, src) in ((slots[i].payload, packed.payload), (slots[i].scales, packed.scales))
                    unsafe_copyto!(pointer(dst), pointer(src), length(src); stream=down, async=true)
                end
                CUDA.record(copied[i], down)
                if step > 1
                    prev = 3-i
                    CUDA.synchronize(copied[prev]; blocking=true)
                    _packed_spatial_copy_tile!(target, slots[prev], first(shard)+lo-plan.segment_rows-1)
                end
                if stop == length(shard)
                    CUDA.synchronize(copied[i]; blocking=true)
                    tail = PackedSpatialBasis{Float32}(view(slots[i].payload, 1:6n*rank),
                        reshape(view(slots[i].scales, 1:cld(n, 32)*rank), cld(n, 32), rank), n, rank)
                    _packed_spatial_copy_tile!(target, tail, first(shard)+lo-1)
                end
            end
            isnothing(check_budget) || check_budget()
        finally
            try
                CUDA.synchronize()
            finally
                try
                    CUDA.synchronize(down)
                finally
                    foreach(_packed_spatial_release!, device)
                    isnothing(scratch) || _dual_region_projection_release!(scratch)
                    isnothing(features) || CUDA.unsafe_free!(features)
                end
            end
        end
    end
    return nothing
end

function _weighted_cur_segments!(target, P, Acal, co, plan, worker_hook, check_budget)
    n, rank = plan.segment_rows, size(co, 2)
    buffers = CUDA.HostMemory[]
    function slot()
        data = _dual_region_pinned_array!(buffers, UInt8, 6n*rank)
        scales = _dual_region_pinned_array!(buffers, Float32, cld(n, 32), rank)
        return PackedSpatialBasis{Float32}(data, scales, n, rank)
    end
    try
        slots = try
            [(slot(), slot()) for _ in plan.gpus]
        catch err
            # Use the existing tiled path if the OS cannot pin the window.
            if err isa CUDA.OutOfGPUMemoryError || (err isa CUDA.CuError && err.code == CUDA.ERROR_OUT_OF_MEMORY)
                return false
            end
            rethrow()
        end
        @sync for i in eachindex(plan.gpus)
            Threads.@spawn _weighted_cur_segment_worker!(target, P, Acal, co, plan.shards[i],
                plan.gpus[i], plan, slots[i], worker_hook, check_budget)
        end
    finally
        free_pinned_buffers!(buffers)
    end
    return true
end
