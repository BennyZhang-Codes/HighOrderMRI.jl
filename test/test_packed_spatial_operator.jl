using Test
using Random
using LinearAlgebra
using CUDA
using AbstractNFFTs
using LinearOperatorCollection

@testset "packed spatial CPU public execution" begin
    d = joint_operator_test_problem(8)
    settings = (; method=:direct_shared, strategy=:global, policy=:dual_region,
        fieldmap=d.fieldmap, csm=d.csm, mask=d.mask, epsilon_H=0.01,
        arrayType=Array, rsvd_chunk=64)
    dense = HighOrderLowRankOp(d.grid, d.kspha, d.times; settings...,
        adaptive_options=(; spatial_storage=:dense))
    packed = nothing
    try
        packed = HighOrderLowRankOp(d.grid, d.kspha, d.times; settings...,
            adaptive_options=(; spatial_storage=:packed24))
        @test packed.basis isa HighOrderMRI.PackedSpatialBasis
        @test packed.basis.payload isa Vector{UInt8}
        @test packed.basis.scales isa Matrix{Float32}
        rng = MersenneTwister(4313)
        data = randn(rng, ComplexF32, size(dense, 1))
        forward, backward = packed * d.x, packed' * data
        reference_forward, reference_backward = dense * d.x, dense' * data
        @test norm(forward-reference_forward) / norm(reference_forward) < 2e-6
        @test norm(backward-reference_backward) / norm(reference_backward) < 2e-6
        @test abs(dot(forward, data)-dot(d.x, backward)) /
            max(abs(dot(forward, data)), abs(dot(d.x, backward))) < 2e-5
        @test all(iszero, backward[.!vec(d.mask)])
        weights = repeat(rand(rng, Float32, packed.nSam*packed.nDyn), packed.nCha)
        weights[1:11:end] .= 0
        expected_normal = dense' * (reference_forward .* weights)
        normal = normalOperator(packed, weights)
        @test norm(normal * d.x-expected_normal) / norm(expected_normal) < 3e-6
        @test isapprox(real(dot(d.x, normal * d.x)), sum(weights .* abs2.(forward)); rtol=2e-5)
    finally
        packed === nothing || close(packed)
        close(dense)
    end
end

@testset "optional packed spatial CUDA execution" begin
    if get(ENV, "HIGHORDERMRI_TEST_PACKED_EXECUTION", "false") == "true"
        CUDA.functional() || error("Packed execution tests require functional CUDA")
        @eval import NonuniformFFTs
        devices = parse.(Int, split(get(ENV, "HIGHORDERMRI_TEST_GPUS", "0,1"), ','))
        isempty(devices) && error("HIGHORDERMRI_TEST_GPUS must select an execution device")
        previous_backend = AbstractNFFTs.active_backend()
        dense = nothing
        try
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            CUDA.device!(first(devices))
            # Reuse the nonconstant 3D integration fixture from test_HighOrderLowRank.
            d = joint_operator_test_problem(8; nCha=3)
            settings = (; method=:direct_shared, strategy=:global, policy=:dual_region,
                fieldmap=d.fieldmap, csm=d.csm, mask=d.mask, epsilon_H=0.01,
                arrayType=CuArray, rsvd_chunk=64)
            dense = HighOrderLowRankOp(d.grid, d.kspha, d.times; settings...,
                gpus=[first(devices)], normal_distribution=:single,
                adaptive_options=(; spatial_storage=:dense))
            rng = MersenneTwister(45113)
            x = CuArray(d.x)
            data = CuArray(randn(rng, ComplexF32, size(dense, 1)))
            npoint = dense.nSam * dense.nDyn
            weights = rand(rng, Float32, npoint)
            weights[1:7:end] .= 0
            forward_reference = Array(dense * x)
            adjoint_reference = Array(dense' * data)
            normal_reference = Array(dense' * (CuArray(forward_reference) .* CuArray(repeat(weights, dense.nCha))))
            configurations = [(:single, :standard), (:single, :batched)]
            if length(devices) >= 2
                append!(configurations, [(:channel, :standard), (:rank, :standard), (:channel, :batched)])
            end
            for (distribution, method) in configurations
                @testset "$distribution / $method" begin
                    CUDA.device!(first(devices))
                    selected_devices = distribution === :single ? [first(devices)] : devices[1:2]
                    op = HighOrderLowRankOp(d.grid, d.kspha, d.times; settings...,
                        gpus=selected_devices, normal_distribution=distribution,
                        normal_method=method, normal_coil_batch_size=2,
                        normal_sample_batch_size=23,
                        adaptive_options=(; spatial_storage=:packed24))
                    try
                        @test op.basis isa HighOrderMRI.PackedSpatialBasis
                        payload = Array(op.basis.payload)
                        scales = Array(op.basis.scales)
                        @test length(payload) == 6op.nVox * size(op.basis, 2)
                        forward = Array(op * x)
                        backward = Array(op' * data)
                        @test norm(forward-forward_reference) / norm(forward_reference) < 4e-5
                        @test norm(backward-adjoint_reference) / norm(adjoint_reference) < 4e-5
                        @test abs(dot(forward, Array(data))-dot(d.x, backward)) /
                            max(abs(dot(forward, Array(data))), abs(dot(d.x, backward))) < 5e-5
                        normal = normalOperator(op, CuArray(repeat(weights, op.nCha)))
                        actual = Array(normal * x)
                        @test norm(actual-normal_reference) / norm(normal_reference) < 5e-5
                        @test norm(Array(op' * data)-adjoint_reference) / norm(adjoint_reference) < 5e-5
                        @test all(iszero, actual[.!vec(d.mask)])
                        @test norm(Array(normal * x)-actual) / norm(actual) < 4e-5
                        owner = op.normal_backend.operator
                        if owner !== nothing
                            @test length(owner.state.shards) == length(selected_devices)
                            @test all(s -> s.basis isa HighOrderMRI.PackedSpatialBasis, owner.state.shards)
                            @test all(s -> length(s.basis.payload) == 6op.nVox * size(s.basis, 2), owner.state.shards)
                            if distribution === :rank
                                @test sum(size(s.basis, 2) for s in owner.state.shards) == size(op.basis, 2)
                                @test all(s -> size(s.basis, 2) == length(s.ranks), owner.state.shards)
                            else
                                @test all(s -> size(s.basis) == size(op.basis), owner.state.shards)
                                primary = first(owner.state.shards).basis
                                @test primary.payload !== op.basis.payload
                                @test primary.scales !== op.basis.scales
                                @test pointer(primary.payload) == pointer(op.basis.payload)
                                @test pointer(primary.scales) == pointer(op.basis.scales)
                            end
                            if method === :batched
                                host_x = d.x[vec(d.mask)]
                                reference = reshape(forward_reference, npoint, dense.nCha)
                                errors = Vector{Float64}(undef, length(owner.state.workers))
                                HighOrderMRI.run_on_workers!(errors, owner.state.workers) do i
                                    shard = owner.state.shards[i]
                                    signal = CUDA.zeros(ComplexF32, npoint, length(shard.channels))
                                    local_x = CuArray(host_x)
                                    try
                                        HighOrderMRI.highorder_batched_forward!(signal, shard.batched_workspace, local_x)
                                        target = reference[:, shard.channels]
                                        return norm(Array(signal)-target) / norm(target)
                                    finally
                                        CUDA.unsafe_free!(signal)
                                        CUDA.unsafe_free!(local_x)
                                    end
                                end
                                @test maximum(errors) < 5e-5
                            end
                            close(normal)
                            @test !owner.state.released
                            close(op)
                            @test owner.state.released
                        end
                        close(op)
                        @test Array(op.basis.payload) == payload
                        @test Array(op.basis.scales) == scales
                        @test norm(Array(op * x)-forward) / norm(forward) < 4e-5
                        @test norm(Array(normalOperator(op, CuArray(repeat(weights, op.nCha))) * x)-actual) / norm(actual) < 5e-5
                    finally
                        close(op)
                    end
                end
            end
        finally
            dense === nothing || close(dense)
            AbstractNFFTs.set_active_backend!(previous_backend)
            CUDA.device!(first(devices))
        end
    else
        @test_skip "Set HIGHORDERMRI_TEST_PACKED_EXECUTION=true to test packed CUDA operators"
    end
end
