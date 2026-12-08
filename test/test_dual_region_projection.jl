using Test
using Random
using LinearAlgebra
using CUDA

@testset "Bounded dual-region spatial projection" begin
    H = HighOrderMRI
    shards = H._dual_region_voxel_shards(129, 3)
    @test reduce(vcat, collect.(shards)) == collect(1:129)
    @test all(mod(first(shard)-1, 32) == 0 for shard in shards)
    @test all(mod(length(shard), 32) == 0 for shard in shards[1:end-1])
    @test length(H._dual_region_voxel_shards(17, 8)) == 1
    @test_throws ArgumentError H._dual_region_voxel_shards(0, 1)
    pair = H._dual_region_voxel_shards(97, 2)
    # Each 32-row block has one Float32 scale per mode, including the short tail.
    packed = [6*64*5+4*2*5, 6*33*5+4*2*5]
    for (width, on_primary) in ((4, true), (8, false))
        extra = H._dual_region_full_shard_bytes(pair, 3, 5, width, on_primary)
        features = [on_primary ? 0 : 64*3*width, 33*3*width]
        @test extra.device == packed+features
        @test extra.host == sum(features)+packed[2]
    end
    rng = Xoshiro(9263)
    P = randn(rng, 97, 3)
    Acal = randn(rng, 13, 3)
    co = randn(rng, ComplexF64, 13, 5)
    exact = ComplexF32.(H._dual_region_phase(-P, Acal)*co)
    for storage in (:dense, :packed24)
        deployed = H._dual_region_parallel_spatial(P, Acal, co;
            gpus=Int[], storage, chunk_size=64, memory_budget_bytes=10_000_000)
        @test deployed.diagnostics.assembly === :host_tiled
        @test !deployed.diagnostics.full_shards
        @test deployed.diagnostics.full_host_factor
        @test deployed.diagnostics.scratch_rows == 64
        @test norm(deployed.spatial_block(1:97)-exact)/norm(exact) < 3e-7
        @test size(deployed.S) == (97, 5)
        expected_bytes = storage === :dense ? 8*97*5 : 6*97*5+4*cld(97, 32)*5
        @test deployed.diagnostics.bytes == expected_bytes
    end
    @test_throws H.DualRegionProjectionBudgetError H._dual_region_parallel_spatial(P, Acal, co;
        gpus=Int[], memory_budget_bytes=1)
    @test_throws ArgumentError H._dual_region_parallel_spatial(P, Acal, co;
        gpus=[0, 0], memory_budget_bytes=10_000_000)
    @test_throws ArgumentError H._dual_region_parallel_spatial(P, Acal, co;
        gpus=Int[], assembly=:primary, memory_budget_bytes=10_000_000)

    if CUDA.functional()
        CUDA.allowscalar(false)
        caller_device = CUDA.device()
        device_ids = collect(0:length(CUDA.devices())-1)
        selected = device_ids[1:min(2, length(device_ids))]
        try
            Pgpu = CUDA.device!(first(selected)) do
                CuArray(P)
            end
            for storage in (:dense, :packed24)
                single = H._dual_region_parallel_spatial(Pgpu, Acal, co;
                    gpus=selected[1:1], storage, chunk_size=64, memory_budget_bytes=10_000_000)
                @test single.diagnostics.assembly === :primary_gpu
                @test !single.diagnostics.full_shards
                @test !single.diagnostics.full_host_factor
                @test single.diagnostics.residency === :gpu
                @test CUDA.device() == caller_device
                single_values = single.spatial_block(1:97)
                @test norm(single_values-exact)/norm(exact) < 5e-7

                multiple = H._dual_region_parallel_spatial(Pgpu, Acal, co;
                    gpus=selected, storage, chunk_size=64, memory_budget_bytes=10_000_000)
                @test multiple.diagnostics.worker_count == length(selected)
                @test multiple.diagnostics.gpus == selected
                @test multiple.diagnostics.full_shards == (storage === :packed24 && length(selected) > 1)
                @test norm(multiple.spatial_block(1:97)-single_values)/norm(single_values) < 5e-7
                @test CUDA.device() == caller_device

                # A primary byte limit only affects full-factor assembly. Each
                # worker still has its independently checked scratch allowance.
                host = H._dual_region_parallel_spatial(Pgpu, Acal, co;
                    gpus=selected, storage, chunk_size=64, primary_memory_bytes=1,
                    memory_budget_bytes=10_000_000)
                @test host.diagnostics.assembly === :host_tiled
                @test !host.diagnostics.full_shards
                @test host.diagnostics.full_host_factor
                host_values = host.spatial_block(1:97)
                @test norm(host_values-single_values)/norm(single_values) < 5e-7
                @test host.diagnostics.primary_budget_bytes == 1

                tight_primary = H._dual_region_parallel_spatial(Pgpu, Acal, co;
                    gpus=selected, storage, chunk_size=64, primary_memory_bytes=21_000,
                    memory_budget_bytes=10_000_000)
                @test tight_primary.diagnostics.assembly === :primary_gpu
                @test tight_primary.diagnostics.scratch_rows == 32
                @test tight_primary.diagnostics.primary_peak_estimate <= 21_000
                @test norm(tight_primary.spatial_block(1:97)-single_values)/norm(single_values) < 5e-7

                q = randn(rng, ComplexF32, 21, 5)
                x = randn(rng, ComplexF32, 97)
                normal(S) = S*(q'*q)*(S'*x)
                @test norm(normal(host_values)-normal(single_values))/norm(normal(single_values)) < 2e-6
                heldout = [1, 32, 33, 64, 65, 96, 97]
                @test host.spatial_block(heldout) ≈ single.spatial_block(heldout) rtol=1e-6
                @test host.diagnostics.host_peak_estimate <= 10_000_000
                if multiple.diagnostics.full_shards
                    host_limit = multiple.diagnostics.host_peak_estimate
                    main_limit = multiple.diagnostics.primary_peak_estimate
                    for (host_budget, main_budget, expect_full) in (
                        (host_limit, main_limit, true),
                        (host_limit-1, main_limit, false),
                        (host_limit, main_limit-1, false),
                    )
                        bounded = H._dual_region_parallel_spatial(Pgpu, Acal, co; gpus=selected,
                            storage, chunk_size=64, primary_memory_bytes=main_budget,
                            memory_budget_bytes=host_budget)
                        @test bounded.diagnostics.assembly === :primary_gpu
                        @test bounded.diagnostics.scratch_rows == multiple.diagnostics.scratch_rows
                        @test bounded.diagnostics.full_shards == expect_full
                        @test Array(bounded.S.payload) == Array(multiple.S.payload)
                        @test Array(bounded.S.scales) == Array(multiple.S.scales)
                        H._dual_region_projection_free_storage!(bounded.S)
                    end
                end
                H._dual_region_projection_free_storage!(single.S)
                H._dual_region_projection_free_storage!(multiple.S)
                H._dual_region_projection_free_storage!(tight_primary.S)
            end
            if length(selected) > 1
                # A wide feature panel makes the remote copy of P the limiting allocation.
                wide_plan(limit) = H._dual_region_projection_plan(4097, 256, 1, 1, selected;
                    storage=:packed24, chunk_size=64, memory_budget_bytes=100_000_000,
                    memory_fraction=1.0, primary_memory_bytes=nothing, device_memory_bytes=limit,
                    assembly=:primary, input_element_bytes=8, input_on_primary=true)
                ample = wide_plan(nothing)
                extra = H._dual_region_full_shard_bytes(ample.shards, 256, 1, 8, true)
                remote_limit = Int(ample.input_bytes+ample.chunk_size*ample.row_bytes+extra.device[2])
                @test ample.primary_peak_estimate < remote_limit
                @test wide_plan(remote_limit).full_shards
                @test !wide_plan(remote_limit-1).full_shards

                started = Threads.Atomic{Bool}(false)
                worker_started = (_, _) -> (started[] = true)
                deadline = () -> started[] && throw(H.WeightedCURTimeLimit())
                failure = try
                    H._dual_region_parallel_spatial(Pgpu, Acal, co; gpus=selected, storage=:packed24,
                        assembly=:primary, worker_hook=worker_started, check_budget=deadline,
                        chunk_size=64, memory_budget_bytes=10_000_000)
                    nothing
                catch err
                    err
                end
                @test started[] && H._weighted_cur_time_failure(failure)
                @test CUDA.device() == caller_device
            end
            @test_throws H.DualRegionProjectionBudgetError H._dual_region_parallel_spatial(Pgpu, Acal, co;
                gpus=selected, device_memory_bytes=1,
                chunk_size=64, memory_budget_bytes=10_000_000)
            @test CUDA.device() == caller_device

            # Audit callbacks query the assembled primary-GPU factor while the
            # builder's independent panels remain sealed until deployment.
            phase_A = 0.005 .* randn(Xoshiro(73103), 96, 2)
            phase_P = 0.25 .* randn(Xoshiro(73104), 80, 2)
            gpu_A, gpu_P = CUDA.device!(first(selected)) do
                CuArray(phase_A), CuArray(phase_P)
            end
            for storage in (:dense, :packed24)
                deploy = H._dual_region_parallel_spatial(selected; storage, assembly=:primary)
                built = H._dual_region_build(gpu_A, gpu_P, collect(1:24), [1, 49, 97];
                    epsilon_H=1e-3, max_extra_tiers=0, chunk_size=64,
                    deploy_spatial=deploy,
                    spatial_bytes_per_entry=storage === :dense ? 8 : 6,
                    spatial_scale_block=storage === :dense ? 0 : 32)
                @test built.construction_status === :computed
                @test built.external_audit_status === :passed
                @test built.mask_error < 1e-3 && built.roi_error < 1e-3
                @test built.deployment.assembly === :primary_gpu
                @test !built.deployment.full_host_factor
                H._dual_region_projection_free_storage!(built.S)
            end
            CUDA.device!(first(selected)) do
                CUDA.unsafe_free!(gpu_A)
                CUDA.unsafe_free!(gpu_P)
            end
            throwing_worker = (gpu, shard) -> gpu == last(selected) && error("injected projection worker failure")
            for storage in (:dense, :packed24)
                @test_throws CompositeException H._dual_region_parallel_spatial(Pgpu, Acal, co;
                    gpus=selected, storage, worker_hook=throwing_worker,
                    chunk_size=64, memory_budget_bytes=10_000_000)
                @test CUDA.device() == caller_device
                recovered = H._dual_region_parallel_spatial(P, Acal, co;
                    gpus=selected, storage, chunk_size=64, memory_budget_bytes=10_000_000)
                @test norm(recovered.spatial_block(1:97)-exact)/norm(exact) < 5e-7
                H._dual_region_projection_free_storage!(recovered.S)
            end
            CUDA.device!(CUDA.device(Pgpu)) do
                CUDA.unsafe_free!(Pgpu)
            end
        finally
            CUDA.device!(caller_device)
        end
    else
        @test_throws ArgumentError H._dual_region_parallel_spatial(P, Acal, co; gpus=[0])
    end
end
