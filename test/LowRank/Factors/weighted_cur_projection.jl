@testset "Weighted CUR bounded temporal projection" begin
    H = HighOrderMRI
    rng = Xoshiro(40952)
    feature_rows = sort!(randperm(rng, 427)[1:211])
    A = view(randn(rng, Float32, 427, 4), feature_rows, :)
    Pj = view(randn(rng, Float32, 18, 4), [1, 4, 6, 7, 11, 14, 18], :)
    L = randn(rng, ComplexF64, size(Pj, 1), 5)
    θ = (2π) .* (Float64.(A) * transpose(Float64.(Pj)))
    exact = ComplexF32.(cis.(θ) * L)
    wrong_sign = ComplexF32.(cis.(-θ) * L)
    host_budget = 100_000
    selected = [1, 31, 32, 33, 63, 64, 65, 97, 128, 129, 160, 210, 211]

    @test norm(exact - wrong_sign) / norm(exact) > 0.2
    for chunk_size in (33, 98)
        result = H._weighted_cur_full_q(A, Pj, L; chunk_size, memory_budget_bytes=host_budget)
        @test result.q isa Matrix{ComplexF32}
        @test result.q ≈ exact rtol=2e-7
        @test result.q[selected, :] ≈ exact[selected, :] rtol=2e-7
        @test result.diagnostics.residency === :host
        @test result.diagnostics.projection_backend === :cpu
        @test result.diagnostics.host_peak_estimate <= host_budget
        @test result.diagnostics.dictionary_bytes == 8length(Pj)
        @test result.diagnostics.phase_entries == size(A, 1)*size(Pj, 1)
    end
    @test_throws DimensionMismatch H._weighted_cur_full_q(A, Pj, @view(L[1:end-1, :]))
    @test_throws H.ProjectionBudgetError H._weighted_cur_full_q(A, Pj, L; memory_budget_bytes=8length(Pj))
    @test_throws H.ProjectionBudgetError H._weighted_cur_full_q(A, Pj, L; memory_budget_bytes=sizeof(exact))
    checkpoint = Ref(0)
    stop_on_cpu = () -> begin
        checkpoint[] += 1
        checkpoint[] == 5 && error("test projection deadline")
        nothing
    end
    @test_throws ErrorException H._weighted_cur_full_q(A, Pj, L; chunk_size=33, check_budget=stop_on_cpu)
    @test checkpoint[] == 5

    if test_enabled("PACKED_EXECUTION") && CUDA.functional()
        CUDA.allowscalar(false)
        ids = test_gpus("0")
        caller_device = CUDA.device()
        try
            for gpus in (ids[1:1], ids)
                result = H._weighted_cur_full_q(A, Pj, L; gpus, chunk_size=33, memory_budget_bytes=host_budget)
                @test CUDA.device() == caller_device
                @test result.q isa Matrix{ComplexF32}
                @test result.q ≈ exact rtol=2e-7
                @test result.q[selected, :] ≈ exact[selected, :] rtol=2e-7
                @test result.diagnostics.gpus == gpus
                @test result.diagnostics.worker_count == length(gpus)
                @test result.diagnostics.projection_backend === :cuda
                @test result.diagnostics.residency === :host
                @test result.diagnostics.host_peak_estimate <= host_budget
                @test vcat(collect.(result.diagnostics.shard_ranges)...) == collect(axes(A, 1))

                # Dense W-CUR also writes spatial factors to the primary GPU.
                # Remote workers reuse a 32-row host buffer for the 19-row tail.
                spatial = H.project_factors(A, Pj, L; gpus, assembly=:primary, chunk_size=32,
                    reuse_dense_workspace=true, memory_budget_bytes=host_budget)
                try
                    @test spatial.diagnostics.assembly === :primary_gpu
                    @test spatial.spatial_block(1:211) ≈ wrong_sign rtol=2e-7
                    @test CUDA.device() == caller_device
                finally
                    H.release_projection_storage!(spatial.S)
                end
            end
            @test_throws H.ProjectionBudgetError H._weighted_cur_full_q(A, Pj, L;
                gpus=ids, memory_budget_bytes=host_budget, device_memory_bytes=1)
            count = Threads.Atomic{Int}(0)
            stop_on_gpu = () -> begin
                Threads.atomic_add!(count, 1) >= 4 && error("test CUDA projection deadline")
                nothing
            end
            @test_throws CompositeException H._weighted_cur_full_q(A, Pj, L;
                gpus=ids, chunk_size=33, memory_budget_bytes=host_budget, check_budget=stop_on_gpu)
            @test CUDA.device() == caller_device
            recovered = H._weighted_cur_full_q(A, Pj, L; gpus=ids, chunk_size=33, memory_budget_bytes=host_budget)
            @test recovered.q ≈ exact rtol=2e-7
            @test CUDA.device() == caller_device
        finally
            CUDA.device!(caller_device)
        end
    end
end

@testset "Weighted CUR resident projection shards" begin
    H = HighOrderMRI
    rng = Xoshiro(6183)
    P = randn(rng, Float32, 401, 5)
    Acal = randn(rng, Float32, 11, 5)
    co = randn(rng, ComplexF64, 11, 7)
    nr = size(co, 2)
    shards = H.projection_voxel_shards(size(P, 1), 2) # 192 rows and 209 with a partial scale block
    ids = test_enabled("PACKED_EXECUTION") && CUDA.functional() ? test_gpus("0") : Int[]
    for storage in (:dense, :packed24)
        # Model two workers without querying CUDA. Each budget fits exactly.
        cpu = H.projection_plan(size(P)..., size(Acal, 1), nr, Int[]; storage, assembly=:host,
            chunk_size=64, memory_budget_bytes=1_000_000, memory_fraction=1.0,
            primary_memory_bytes=nothing, device_memory_bytes=nothing)
        @test isnothing(H._weighted_cur_shard_plan(cpu, P, nr))
        scratch = cpu.input_bytes + cpu.chunk_size*cpu.row_bytes
        device = [scratch + length(s)*size(P, 2)*sizeof(Float32) +
            H.projection_storage_bytes(length(s), nr, storage) for s in shards]
        host = cpu.host_peak_estimate + sizeof(P)
        plan = merge(cpu, (; gpus=[0, 1], shards, primary_peak_estimate=scratch,
            host_budget_bytes=host, primary_budget_bytes=device[1], device_budget_bytes=device))
        resident = H._weighted_cur_shard_plan(plan, P, nr)
        @test resident.host_peak_estimate == host
        @test resident.primary_peak_estimate == device[1]
        for limit in ((; host_budget_bytes=host-1), (; primary_budget_bytes=device[1]-1),
                (; device_budget_bytes=[device[1], device[2]-1]))
            @test isnothing(H._weighted_cur_shard_plan(merge(plan, limit), P, nr))
        end

        length(ids) >= 2 || continue
        gpus = ids[1:2]
        CUDA.device!(last(gpus)) do
            caller = CUDA.device()
            project(; kwargs...) = H.project_factors(P, Acal, co; gpus, storage, assembly=:host,
                chunk_size=64, reuse_dense_workspace=true, kwargs...)
            tiled = project()
            fail = (gpu, _) -> gpu == last(gpus) && error("injected shard failure")
            @test_throws CompositeException project(resident_shards=true, worker_hook=fail)
            @test CUDA.device() == caller
            retry = project(resident_shards=true, pipeline_packed=storage === :packed24)
            @test retry.diagnostics.shard_resident
            @test retry.diagnostics.assembly === :host_shards
            @test retry.diagnostics.shard_ranges == shards
            @test CUDA.device() == caller
            fallback = project(resident_shards=true, device_memory_bytes=tiled.diagnostics.primary_peak_estimate)
            @test !fallback.diagnostics.shard_resident
            @test fallback.diagnostics.assembly === :host_tiled
            if storage === :dense
                @test retry.S == fallback.S == tiled.S
            else
                @test retry.S.payload == fallback.S.payload == tiled.S.payload
                @test retry.S.scales == fallback.S.scales == tiled.S.scales
            end
            @test CUDA.device() == caller
        end
    end
end

@testset "Weighted CUR segmented Packed24 return" begin
    H = HighOrderMRI
    rng = Xoshiro(3058)
    P = randn(rng, Float32, 513*32+17, 3)
    A = randn(rng, Float32, 8, 3)
    co = randn(rng, ComplexF64, 8, 3)
    project(features; kwargs...) = H._dual_region_parallel_spatial(features, A, co;
        storage=:packed24, assembly=:host, chunk_size=32, kwargs...)
    cpu = project(P[1:65, :]; pipeline_packed=true)
    @test cpu.diagnostics.assembly === :host_tiled
    @test cpu.diagnostics.projection_backend === :cpu

    if test_enabled("PACKED_EXECUTION") && CUDA.functional()
        ids = test_gpus("0")
        caller = CUDA.device()
        # Cancel after the first asynchronous transfer was queued. Retry with
        # the same device and exercise slot reuse plus a partial scale block.
        count = Threads.Atomic{Int}(0)
        deadline() = Threads.atomic_add!(count, 1) >= 260 ? error("test segment deadline") : nothing
        @test_throws CompositeException project(P; gpus=ids[1:1], pipeline_packed=true, check_budget=deadline)
        @test CUDA.device() == caller
        for gpus in (ids[1:1], ids)
            tiled = project(P; gpus)
            staged = project(P; gpus, pipeline_packed=true)
            @test tiled.diagnostics.assembly === :host_tiled
            @test staged.diagnostics.assembly === :host_segments
            @test staged.diagnostics.host_peak_estimate > tiled.diagnostics.host_peak_estimate
            @test staged.diagnostics.primary_peak_estimate <= minimum(staged.diagnostics.device_budget_bytes)
            @test staged.S.payload == tiled.S.payload
            @test staged.S.scales == tiled.S.scales
            @test CUDA.device() == caller
        end
        small = P[1:161, :]
        tiled = project(small; gpus=ids)
        for budget in ((; memory_budget_bytes=tiled.diagnostics.host_peak_estimate),
                       (; device_memory_bytes=tiled.diagnostics.primary_peak_estimate))
            fallback = project(small; gpus=ids, pipeline_packed=true, budget...)
            @test fallback.diagnostics.assembly === :host_tiled
            @test fallback.S.payload == tiled.S.payload
            @test fallback.S.scales == tiled.S.scales
        end
    end
end
