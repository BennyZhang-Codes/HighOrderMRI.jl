@testset "Explicit multi-GPU independent reference" begin
    if CUDA.functional() && length(collect(CUDA.devices())) >= 2
        CUDA.allowscalar(false)
        CUDA.math_mode!(CUDA.PEDANTIC_MATH)
        ids = collect(0:min(4, length(collect(CUDA.devices())) - 1))
        CUDA.device!(first(ids))
        for T in (Float32, Float64), (nt, nc) in ((9, 3), (16, 33))
            rng = MersenneTwister(920 + nt + nc)
            grid = Grid(4, 3, 2, T(0.04), T(0.03), T(0.02))
            ns = 13
            kspha = randn(rng, T, nt, ns)
            times = T.(range(0.001, 0.015; length=ns))
            fieldmap = T.(reshape(range(-33, 57; length=24), 4, 3, 2))
            csm = randn(rng, Complex{T}, 4, 3, 2, nc)
            mask = trues(4, 3, 2)
            mask[1] = mask[13] = false
            x = randn(rng, Complex{T}, 24)
            y = randn(rng, Complex{T}, ns * nc)
            w = randn(rng, Complex{T}, ns * nc) .+ T(0.7)
            A = explicit_reference_matrix(grid, kspha, times, fieldmap, csm, mask)
            D = abs2.(ComplexF64.(w))
            expected_forward = A * x
            expected_adjoint = A' * y
            expected_normal = A' * (D .* expected_forward)
            expected_rhs = A' * (D .* y)
            tol = T === Float32 ? 3e-5 : 2e-12
            xgpu, ygpu, wgpu = CuArray(x), CuArray(y), CuArray(w)
            backends = (
                (:direct, :kernel), (:blocked, :kernel), (:blocked, :gemm),
                (:cached, :gemm), (:cached_full, :gemm),
            )
            for (backend, phase_backend) in backends
                op = HighOrderExplicitOp(grid, kspha, times; implementation=:kernel, gpus=ids,
                    fieldmap, csm, mask, backend, phase_backend, block_size=4)
                forward = Array(op * xgpu)
                backward = Array(op' * ygpu)
                normal = normalOperator(WeightingOp(wgpu, 1) ∘ op)
                output = Array(normal * xgpu)
                rhs = Array(op' * CuArray(Complex{T}.(D .* y)))
                @test norm(forward - expected_forward) / norm(expected_forward) < tol
                @test norm(backward - expected_adjoint) / norm(expected_adjoint) < tol
                @test norm(output - expected_normal) / norm(expected_normal) < tol
                @test norm(rhs - expected_rhs) / norm(expected_rhs) < tol
                @test abs(dot(forward, y) - dot(x, backward)) / max(norm(forward) * norm(y), 1) < tol
                @test all(iszero, output[.!vec(mask)])
                @test norm(Array(normal * (2xgpu)) - 2output) / norm(output) < 2tol
                @test iszero(norm(Array(normal * zero(xgpu))))
                @test norm(Array(normal * xgpu) - output) / norm(output) < tol
                @test LinearOperators.storage_type(op) <: CuArray
                @test LinearOperators.storage_type(normal) <: CuArray
                raw_normal = explicit_gpu_normal(op; weights=wgpu)
                @test norm(Array(raw_normal * xgpu) - output) / norm(output) < tol
                @test_throws ArgumentError normalOperator(op, fill(-one(T), ns))
                @test_throws ArgumentError normalOperator(op, fill(Complex{T}(1, 1), ns))
                close(op)
                @test close(op) === nothing
                @test_throws ArgumentError mul!(similar(xgpu), normal, xgpu)
            end
        end

        grid = Grid(2, 2, 1, 0.01f0, 0.01f0, 0.01f0)
        K = zeros(Float32, 9, 3)
        times = zeros(Float32, 3)

        # A caller can select another device between construction, normal
        # setup, application and close. The workspace still belongs to GPU 0.
        CUDA.device!(last(ids))
        op = HighOrderExplicitOp(grid, K, times; implementation=:kernel, gpus=[first(ids)], backend=:blocked, block_size=2)
        @test CUDA.deviceid(CUDA.device()) == first(ids)
        xgpu = CUDA.ones(ComplexF32, 4)
        output = similar(xgpu)
        CUDA.device!(last(ids))
        normal = normalOperator(op)
        @test CUDA.deviceid(CUDA.device()) == first(ids)
        CUDA.device!(last(ids))
        mul!(output, normal, xgpu)
        @test Array(output) ≈ fill(3f0, 4)
        CUDA.device!(last(ids))
        close(op)
        @test CUDA.deviceid(CUDA.device()) == first(ids)

        # Constructor failures must drain jobs and stop their workers, allowing
        # the next construction to proceed normally.
        @test_throws HighOrderMRI.DistributedGPUWorkerError HighOrderExplicitOp(
            grid, K, times; implementation=:kernel, gpus=ids[1:2], backend=:blocked, phase_backend=:invalid)

        @testset "Explicit setup failure on $site" for site in (:worker, :coordinator)
            CUDA.device!(last(ids))
            tasks = Vector{Task}(undef, 2)
            operators = Vector{HighOrderMRI.ExplicitGPUOp}(undef, 2)
            shards = Vector{HighOrderMRI.ExplicitGPUShard}(undef, 2)
            # Fail a host allocation after the device buffers exist, either on
            # the second worker or after both shards reach the coordinator.
            nCha = site === :coordinator ? -1 : 1
            failure = site === :worker ? HighOrderMRI.DistributedGPUWorkerError : ArgumentError
            @test_throws failure HighOrderMRI.build_explicit_multi_gpu_op(ids[1:2], Float32, 4, 2, nCha) do i
                tasks[i] = current_task()
                rows = i:i
                operators[i] = HighOrderMRI.ExplicitGPUOp(grid, K[:, rows], times[rows]; backend=:cached)
                site === :worker && i == 2 && (operators[i].state.nCha = -1)
                shards[i] = HighOrderMRI.ExplicitGPUShard(ids[i], rows, operators[i])
            end
            @test CUDA.deviceid(CUDA.device()) == last(ids)
            @test all(istaskdone, tasks)
            @test all(local_op -> local_op.state.released, operators)
            @test isassigned(shards, 1)
            @test isassigned(shards, 2) == (site === :coordinator)
            for i in eachindex(shards)
                isassigned(shards, i) || continue
                shard = shards[i]
                for buffer in (shard.input, shard.output, shard.signal)
                    @test_throws ArgumentError CUDA.device(buffer)
                end
                @test close(shard) === nothing
            end
        end

        op = HighOrderExplicitOp(grid, K, times; implementation=:kernel, gpus=ids[1:2], backend=:blocked, block_size=2)
        state = op.gpu_operator.state
        tasks = [worker.task for worker in state.workers]
        weights = CUDA.ones(Float32, 3)
        normal = normalOperator(op, weights)
        diagonals = [only(shard.op.state.normal_diagonals).value for shard in state.shards]
        @test Array(normal * xgpu) ≈ fill(3f0, 4)
        signal = CUDA.ones(ComplexF32, 3)
        mul!(signal, op, xgpu, 1f0, 1f0)
        @test Array(signal) ≈ fill(3f0, 3)
        scratch = (op.Mv, op.Mtu)
        @test length.(scratch) == (3, 4)
        CUDA.device!(last(ids))
        @test close(op) === nothing
        @test CUDA.deviceid(CUDA.device()) == first(ids)
        @test length(tasks) == 2 && all(istaskdone, tasks)
        @test isempty(state.workers) && isempty(state.shards)
        @test isempty(state.host_input) && isempty(state.host_output) && isempty(state.host_signal)
        for buffer in (diagonals..., scratch...)
            @test_throws ArgumentError CUDA.device(buffer)
        end
        @test Array(signal) ≈ fill(3f0, 3)
        @test Array(weights) == ones(Float32, 3)
        @test_throws ArgumentError mul!(output, normal, xgpu)
        @test close(op) === nothing
    else
        @test_skip "At least two CUDA devices are required"
    end
end
