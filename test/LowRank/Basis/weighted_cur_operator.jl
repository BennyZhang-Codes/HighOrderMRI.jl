function weighted_cur_test_settings(data)
    return (; method=:direct_shared, strategy=:global, policy=:weighted_cur,
        fieldmap=data.fieldmap, csm=data.csm, mask=data.mask, epsilon_H=0.008,
        rsvd_chunk=43)
end

@testset "Weighted CUR masked host inputs" begin
    H = HighOrderMRI
    rng = Xoshiro(4319)
    # The last case crosses both the 65,536-voxel and 16,384-sample block boundaries.
    for (dims, ns, nterm, recon_terms) in (((8, 9, 1), 7, 9, "001"), ((9, 8, 7), 11, 9, "111"),
            ((9, 8, 1), 13, 16, "1101"), ((43, 42, 40), 8193, 16, "1111"))
        grid = Grid(dims..., 0.0008f0, 0.0013f0, 0.0009f0)
        mask = trues(dims)
        mask[1:13:end] .= false
        idx = Int32.(findall(vec(mask)))
        k = randn(rng, Float32, nterm, ns, 2)
        nominal = randn(rng, Float32, 3, ns, 2)
        times = rand(rng, Float32, ns, 2)
        fieldmap = randn(rng, Float32, dims)
        csm = randn(rng, ComplexF32, dims..., 3)
        terms = H.lowrank_geometry(grid, nterm).residual_term_range
        ref = H.lowrank_inputs(grid, k, times, nominal, mask, csm, fieldmap, terms;
            recon_terms, concomitant=nothing)
        a, p = H.lowrank_phase_matrices(ref.times_host, ref.fieldmap_host, ref.bf_err_host, ref.kspha_err_host)

        prepared = H.prep_kspha(k, nominal, nterm; recon_terms)
        inputs = (grid.x, grid.y, grid.z, prepared, times, fieldmap, idx, csm)
        original = map(copy, inputs)
        A, P = H.weighted_cur_phase_matrices(grid, prepared, times, fieldmap, idx, terms)
        @test A == a
        @test P == p
        @test H.masked_coil_maps(csm, idx) == ref.csm_host
        @test inputs == original
    end
end

@testset "Rounded Weighted CUR public operator" begin
    for nz in (1, 5, 8)
        data = joint_operator_test_problem(nz)
        settings = weighted_cur_test_settings(data)
        report = Ref{Any}()
        sampling = (; time_samples=24, space_samples=32, roi_fraction=0.2)
        op = HighOrderLowRankOp(data.grid, data.kspha, data.times; settings...,
            adaptive_options=sampling, joint_basis_report=report)
        packed = nothing
        try
            @test report[].construction_status === :computed
            @test report[].rank == size(op.basis, 2)
            @test !hasproperty(report[], :q) && !hasproperty(report[], :S)
            @test report[].selected_indices === nothing
            @test max(report[].mask_error, report[].roi_error) <= settings.epsilon_H

            packed = HighOrderLowRankOp(data.grid, data.kspha, data.times; settings...,
                adaptive_options=(; sampling..., fixed_rank=report[].rank, spatial_storage=:packed24))
            @test packed.basis isa HighOrderMRI.PackedSpatialBasis
            rng = Random.Xoshiro(681+nz)
            y = randn(rng, ComplexF32, size(op, 1))
            x = data.x
            yexact = data.exact * x[vec(data.mask)]
            @test norm(packed*x-yexact) / norm(yexact) < 0.015
            @test norm(packed*x-op*x) / norm(op*x) < 3e-6
            @test norm(packed'*y-op'*y) / norm(op'*y) < 3e-6
            @test dot(packed*x,y) ≈ dot(x,packed'*y) rtol=2e-5
            @test all(iszero, (packed'*y)[.!vec(data.mask)])

            D = rand(rng, Float32, op.nSam*op.nDyn)
            D[1:5:end] .= 0
            weights = repeat(D, op.nCha)
            rhs = packed' * (weights .* y)
            @test norm(rhs-op'*(weights.*y)) / norm(rhs) < 3e-6
            expected = packed' * (weights .* (packed*x))
            normal = normalOperator(packed, weights)
            @test norm(normal*x-expected) / norm(expected) < 3e-6
            λ = 0.01f0
            @test real(dot(x, normal*x + λ*x)) ≈ sum(weights.*abs2.(packed*x)) + λ*sum(abs2,x) rtol=2e-5
        finally
            isnothing(packed) || close(packed)
            close(op)
            close(op)
        end
    end

    data = joint_operator_test_problem(1)
    settings = weighted_cur_test_settings(data)
    @test_throws ArgumentError HighOrderLowRankOp(data.grid, data.kspha, data.times;
        policy=:weighted_cur)
    @test_throws ArgumentError HighOrderLowRankOp(data.grid, data.kspha, data.times; settings..., epsilon_H=nothing)
    @test_throws ArgumentError HighOrderLowRankOp(data.grid, data.kspha, data.times; settings...,
        adaptive_options=(; epsilon_H=0.008))
    @test_throws ArgumentError HighOrderLowRankOp(data.grid, data.kspha, data.times; settings...,
        adaptive_options=(; unused=1))
    @test_throws ArgumentError HighOrderLowRankOp(data.grid, data.kspha, data.times; settings...,
        shared_rank_max=3, adaptive_options=(; fixed_rank=4, roi_fraction=0.2))
    report = Ref{Any}()
    @test_throws ErrorException HighOrderLowRankOp(data.grid, data.kspha, data.times; settings...,
        joint_basis_report=report, adaptive_options=(; max_memory_bytes=1))
    @test report[].failure_reason === :memory_budget
    @test !hasproperty(report[], :S)
end

@testset "Weighted CUR physical terms and Fourier center" begin
    data = joint_operator_test_problem(5)
    nSam, nDyn = size(data.times)
    rng = Random.Xoshiro(436)
    third_order = 5f-6 .* randn(rng, Float32, 7, nSam, nDyn)
    kspha = cat(data.kspha, third_order; dims=1)
    concomitant = 4f-5 .* randn(rng, Float32, 4, nSam, nDyn)
    nominal = 0.85f0 .* kspha[2:4, :, :]
    y = randn(rng, ComplexF32, size(data.exact, 1))
    for correct_center in (true, false)
        # The Fourier nodes are unchanged by center correction. Offset the
        # Explicit zeroth term to evaluate the same uncorrected grid indices.
        explicit_kspha = copy(kspha)
        correct_center || (explicit_kspha[1, :, :] .-= 0.5f0*data.grid.Δx .* nominal[1, :, :])
        fieldmap = correct_center ? data.fieldmap : zero(data.fieldmap)
        inputs = (; fieldmap, data.csm, data.mask, concomitant, recon_terms="1011")
        explicit = HighOrderExplicitOp(data.grid, reshape(explicit_kspha, 16, :), vec(data.times);
            inputs..., concomitant=reshape(concomitant, 4, :), k_nominal=reshape(nominal, 3, :), arrayType=Array)
        report = Ref{Any}()
        op = HighOrderLowRankOp(data.grid, kspha, data.times; inputs..., k_nominal=nominal,
            method=:direct_shared, strategy=:global, policy=:weighted_cur,
            nfft_center_correction=correct_center, epsilon_H=0.002, joint_basis_report=report,
            adaptive_options=(; roi_fraction=0.2, time_samples=32, space_samples=64))
        try
            expected = explicit*data.x
            expected_adjoint = explicit'*y
            @test report[].independent_audit_pass
            @test norm(op*data.x-expected)/norm(expected) < 0.004
            @test norm(op'*y-expected_adjoint)/norm(expected_adjoint) < 0.004
        finally
            close(op)
        end
    end
end

@testset "Optional CUDA Weighted CUR execution" begin
    if test_enabled("PACKED_EXECUTION")
        devices = test_gpus()
        previous = AbstractNFFTs.active_backend()
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            CUDA.device!(first(devices))
            data = joint_operator_test_problem(5; nCha=6)
            settings = weighted_cur_test_settings(data)
            sampling = (; time_samples=24, space_samples=32, roi_fraction=0.2, fixed_rank=5,
                spatial_storage=:packed24)
            cpu = HighOrderLowRankOp(data.grid, data.kspha, data.times; settings...,
                adaptive_options=sampling)
            reference = HighOrderLowRankOp(data.grid, data.kspha, data.times; settings...,
                arrayType=CuArray, gpus=devices[1:1],
                adaptive_options=(; sampling..., spatial_storage=:dense))
            cuda_x = CuArray(data.x)
            rng = Random.Xoshiro(6104)
            y = randn(rng, ComplexF32, size(reference,1))
            D = rand(rng, Float32, reference.nSam*reference.nDyn)
            D[1:9:end] .= 0
            weights = repeat(D, reference.nCha)
            exact_f = Array(reference*cuda_x)
            exact_h = Array(reference'*CuArray(y))
            exact_n = Array(reference'*CuArray(weights.*exact_f))
            # CPU and CUDA plans have their own interpolation discrepancies.
            # Compare CPU/GPU factors directly, then compare execution on the
            # same CUDA backend so the partitioning check isolates sharding.
            cpu_basis = HighOrderMRI._packed_spatial_block(cpu.basis, 1:cpu.nVox)
            @test norm(Array(reference.q)-cpu.q) / norm(cpu.q) < 5e-7
            @test norm(Array(reference.basis)-cpu_basis) / norm(cpu_basis) < 5e-7
            caller_device = CUDA.CuDevice(last(devices))
            CUDA.device!(caller_device)
            @test_throws ErrorException HighOrderLowRankOp(data.grid, data.kspha, data.times; settings...,
                arrayType=CuArray, gpus=devices[1:1],
                adaptive_options=(; sampling..., max_memory_bytes=1))
            @test CUDA.device() == caller_device
            configs = [(:single, :standard, 1), (:single, :batched, 1)]
            for count in intersect([2,3,5], 1:length(devices))
                push!(configs, (:channel, :standard, count), (:rank, :standard, count))
            end
            try
                for (distribution, method, count) in configs
                    @testset "$distribution $method on $count CUDA devices" begin
                        report = Ref{Any}()
                        CUDA.device!(caller_device)
                        op = HighOrderLowRankOp(data.grid,data.kspha,data.times; settings...,
                            arrayType=CuArray, gpus=devices[1:count], normal_distribution=distribution,
                            normal_method=method, normal_coil_batch_size=2,
                            normal_sample_batch_size=23, adaptive_options=sampling, joint_basis_report=report)
                        try
                            @test CUDA.device() == caller_device
                            CUDA.device!(first(devices))
                            @test report[].rank == 5
                            @test report[].independent_audit_pass
                            @test (op.basis.payload isa Vector{UInt8}) == (distribution === :rank)
                            @test norm(Array(op*cuda_x)-exact_f) / norm(exact_f) < 5e-5
                            @test norm(Array(op'*CuArray(y))-exact_h) / norm(exact_h) < 5e-5
                            normal=normalOperator(op, CuArray(weights))
                            @test norm(Array(normal*cuda_x)-exact_n) / norm(exact_n) < 5e-5
                            @test real(dot(data.x,Array(normal*cuda_x))) ≈ sum(weights.*abs2.(exact_f)) rtol=5e-5
                        finally
                            close(op)
                            close(op)
                        end
                        @test op.normal_backend.operator === nothing
                    end
                end
            finally
                close(reference)
                close(cpu)
            end
        finally
            AbstractNFFTs.set_active_backend!(previous)
            CUDA.device!(first(devices))
        end
    else
        @test_skip "Set HIGHORDERMRI_TEST_PACKED_EXECUTION=true to test CUDA W-CUR"
    end
end
