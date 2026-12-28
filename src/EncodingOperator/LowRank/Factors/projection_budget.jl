struct ProjectionBudgetError <: Exception
    message::String
end

Base.showerror(io::IO, error::ProjectionBudgetError) = print(io, error.message)

"""
    projection_memory_budget(A; memory_fraction, max_memory_bytes, backend_cuda=A isa CuArray)

Return the free memory and projection budget in bytes for the host and
the active GPU. On the CPU both budgets use the same free host memory.
Each budget is `floor(Int, memory_fraction * available)`, capped at
`max_memory_bytes` when supplied.
"""
function projection_memory_budget(
    A;
    memory_fraction,
    max_memory_bytes,
    backend_cuda = A isa CuArray,
    )
    host_available = Int(min(Sys.free_memory(), typemax(Int)))
    backend_available = backend_cuda ? Int(min(CUDA.free_memory(), typemax(Int))) : host_available
    host_budget = floor(Int, memory_fraction * host_available)
    backend_budget = floor(Int, memory_fraction * backend_available)
    if !isnothing(max_memory_bytes)
        host_budget = min(host_budget, max_memory_bytes)
        backend_budget = min(backend_budget, max_memory_bytes)
    end
    return (; host_available, backend_available, host_budget, backend_budget,
        memory_fraction, max_memory_bytes, backend=backend_cuda ? :cuda : :cpu)
end

"""Partition voxel ordinals into contiguous shards aligned to 32-site scale blocks."""
function projection_voxel_shards(nv::Int, workers::Int)
    nv > 0 && workers > 0 || throw(ArgumentError("projection requires voxels and workers"))
    blocks = cld(nv, 32)
    count = min(workers, blocks)
    return [(32fld((i-1)*blocks, count)+1):min(32fld(i*blocks, count), nv) for i in 1:count]
end

function projection_storage_bytes(nv, rank, storage)
    bytes = storage === :dense ? 8BigInt(nv)*rank :
        6BigInt(nv)*rank+4BigInt(cld(nv, 32))*rank
    return Int(min(bytes, typemax(Int)))
end

function projection_shard_bytes(shards, nf, rank, input_element_bytes, input_on_primary)
    # A worker retains its local packed factor and, unless it can view P in
    # place, its own copy of the spatial features. Remote results cross the
    # host once and remain pinned until the primary has assembled them.
    device = BigInt[]
    host = BigInt(0)
    for (i, shard) in enumerate(shards)
        packed = projection_storage_bytes(length(shard), rank, :packed24)
        features = i == 1 && input_on_primary ? 0 : BigInt(length(shard))*nf*input_element_bytes
        push!(device, packed+features)
        host += features+(i == 1 ? 0 : packed)
    end
    return (; device, host)
end

function projection_plan(nv, nf, ncal, rank, gpus;
    storage, chunk_size, memory_budget_bytes, memory_fraction,
    primary_memory_bytes, device_memory_bytes, assembly, input_element_bytes=8, input_on_primary=false,
)
    storage in (:dense, :packed24) || throw(ArgumentError("projection storage must be :dense or :packed24"))
    assembly in (:auto, :host, :primary) || throw(ArgumentError("projection assembly must be :auto, :host or :primary"))
    chunk_size > 0 && memory_budget_bytes > 0 || throw(ArgumentError("projection memory and chunk budgets must be positive"))
    isfinite(memory_fraction) && 0 < memory_fraction <= 1 || throw(ArgumentError("projection memory_fraction must lie in (0,1]"))
    for bound in (primary_memory_bytes, device_memory_bytes)
        isnothing(bound) || (bound isa Integer && bound >= 0) ||
            throw(ArgumentError("projection device byte limits must be nothing or nonnegative integers"))
    end
    isempty(gpus) || all(gpu -> gpu < length(CUDA.devices()), gpus) ||
        throw(ArgumentError("projection GPU ID is unavailable"))
    assembly === :primary && isempty(gpus) && throw(ArgumentError("primary assembly requires a GPU"))
    output_bytes = projection_storage_bytes(nv, rank, storage)
    input_bytes = 8BigInt(ncal)*nf+16BigInt(ncal)*rank
    # Workspace: FP64 spatial tile and phase angles, ComplexF64 physical phase
    # and product, ComplexF32 deployed tile, plus encoded output and host staging.
    row_bytes = 24ncal+24rank+16nf+(storage === :packed24 ? 7rank : 0)
    host_row_bytes = 16nf+(storage === :dense ? 16rank : 14rank)
    shards = projection_voxel_shards(nv, max(length(gpus), 1))
    active_gpus = isempty(gpus) ? Int[] : gpus[1:length(shards)]
    available = [CUDA.device!(gpu) do
        Int(min(CUDA.free_memory(), typemax(Int)))
    end for gpu in active_gpus]
    budgets = [min(floor(Int, memory_fraction*free),
        isnothing(device_memory_bytes) ? typemax(Int) : device_memory_bytes) for free in available]
    primary_budget = isempty(budgets) ? 0 : min(first(budgets),
        isnothing(primary_memory_bytes) ? typemax(Int) : primary_memory_bytes)
    minimum_scratch = input_bytes+32BigInt(row_bytes)
    primary_fits = !isempty(gpus) && output_bytes+minimum_scratch <= primary_budget
    assembly === :primary && !primary_fits && throw(ProjectionBudgetError("primary GPU cannot hold projected factor, calibration inputs and minimum scratch within its byte budget"))
    actual_assembly = assembly !== :host && primary_fits ? :primary_gpu : :host_tiled
    # Reserve a snapshot plus conversion/CPU-workspace ownership. This also
    # covers the transient FP32 host copy when calibration is widened to FP64.
    # GPU workers own their device copies under the separate device budget.
    host_fixed = 2input_bytes+(actual_assembly === :host_tiled ? output_bytes : 0)
    host_fixed < memory_budget_bytes || throw(ProjectionBudgetError("projection factor and calibration inputs exceed the host byte budget"))
    host_tile_limit = fld(max(0, memory_budget_bytes-Int(host_fixed)), max(1, length(shards)*host_row_bytes))
    chunk = min(max(32, chunk_size), max(nv, 32), host_tile_limit)
    if isempty(active_gpus)
        cpu_tile_limit = fld(max(0, memory_budget_bytes-Int(host_fixed)), row_bytes+host_row_bytes)
        chunk = min(chunk, cpu_tile_limit)
    else
        for (i, budget) in enumerate(budgets)
            fixed = input_bytes+(actual_assembly === :primary_gpu && i == 1 ? output_bytes : 0)
            effective_budget = actual_assembly === :primary_gpu && i == 1 ? min(budget, primary_budget) : budget
            tile_limit = fld(max(0, effective_budget-Int(min(fixed, typemax(Int)))), row_bytes)
            chunk = min(chunk, tile_limit)
        end
    end
    chunk = 32fld(chunk, 32)
    chunk >= 32 || throw(ProjectionBudgetError("projection byte budget cannot hold one aligned 32-voxel scratch tile per worker"))
    scratch = input_bytes+chunk*row_bytes
    primary_peak_estimate = isempty(gpus) ? 0 :
        (actual_assembly === :primary_gpu ? output_bytes : 0)+Int(scratch)
    host_peak_estimate = Int(host_fixed)+length(shards)*chunk*host_row_bytes+
        (isempty(active_gpus) ? chunk*row_bytes : 0)
    full_shards = false
    if storage === :packed24 && actual_assembly === :primary_gpu && length(active_gpus) > 1 && input_element_bytes > 0
        extra = projection_shard_bytes(shards, nf, rank, input_element_bytes, input_on_primary)
        primary_full = primary_peak_estimate+first(extra.device)
        host_full = host_peak_estimate+extra.host
        full_shards = host_full <= memory_budget_bytes && primary_full <= primary_budget &&
            all(i -> scratch+extra.device[i] <= budgets[i], 2:length(budgets))
        if full_shards
            primary_peak_estimate = Int(primary_full)
            host_peak_estimate = Int(host_full)
        end
    end
    return (; storage, assembly=actual_assembly, full_shards, output_bytes, input_bytes=Int(input_bytes),
        row_bytes, host_row_bytes, chunk_size=chunk, shards, gpus=active_gpus,
        device_available_bytes=available, device_budget_bytes=budgets,
        primary_budget_bytes=primary_budget, host_budget_bytes=memory_budget_bytes,
        host_peak_estimate, primary_peak_estimate)
end

const _dual_region_memory_budget = projection_memory_budget
