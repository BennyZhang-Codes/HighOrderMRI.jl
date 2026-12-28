function test_explicit_gpu_case(::Type{T}, shape, nt, nc) where {T}
    rng = MersenneTwister(1234 + nt + nc)
    grid = Grid(shape..., T(0.07), T(0.08), T(0.09))
    ns = 11
    times = T.(range(0.001, 0.009; length=ns))
    kspha = T.(randn(rng, nt, ns))
    fieldmap = T.(reshape(range(-37, 49; length=prod(shape)), shape))
    csm = randn(rng, Complex{T}, shape..., nc)
    mask = trues(shape)
    mask[1] = mask[end - 1] = false
    x = randn(rng, Complex{T}, prod(shape))
    y = randn(rng, Complex{T}, ns * nc)
    w = randn(rng, Complex{T}, ns) .+ T(0.7)
    A = explicit_reference_matrix(grid, kspha, times, fieldmap, csm, mask)
    D = repeat(abs2.(ComplexF64.(w)), nc)
    expected_forward = A * x
    expected_adjoint = A' * y
    expected_normal = A' * (D .* expected_forward)
    expected_rhs = A' * (D .* y)
    tol = T === Float32 ? 3e-5 : 2e-12

    xgpu, ygpu, wgpu = CuArray(x), CuArray(y), CuArray(w)
    backends = (
        (:direct, :kernel), (:blocked, :kernel), (:blocked, :gemm),
        (:cached, :kernel), (:cached, :gemm), (:cached_full, :gemm),
    )
    previous = nothing
    for (backend, phase_backend) in backends, block_size in (4, 7)
        op = HighOrderExplicitOp(grid, kspha, times; implementation=:kernel,
            fieldmap, csm, mask, backend, phase_backend, block_size)
        forward = Array(op * xgpu)
        backward = Array(op' * ygpu)
        @test norm(forward - expected_forward) / norm(expected_forward) < tol
        @test norm(backward - expected_adjoint) / norm(expected_adjoint) < tol
        @test abs(dot(forward, y) - dot(x, backward)) / max(norm(forward) * norm(y), 1) < tol
        @test all(iszero, backward[.!vec(mask)])

        weighted = WeightingOp(wgpu, nc) ∘ op
        normal = normalOperator(weighted)
        result = Array(normal * xgpu)
        raw_result = Array(explicit_gpu_normal(op; weights=wgpu) * xgpu)
        diagonal_result = Array(normalOperator(op, CuArray(T.(D))) * xgpu)
        rhs = Array(weighted' * (CuArray(repeat(w, nc)) .* ygpu))
        @test norm(result - expected_normal) / norm(expected_normal) < tol
        @test norm(raw_result - expected_normal) / norm(expected_normal) < tol
        @test norm(diagonal_result - expected_normal) / norm(expected_normal) < tol
        @test norm(rhs - expected_rhs) / norm(expected_rhs) < tol
        @test real(dot(x, result)) >= 0
        @test norm(Array(normal * (2xgpu)) - 2result) / norm(result) < 2tol
        @test iszero(norm(Array(normal * zero(xgpu))))
        @test norm(Array(normal * xgpu) - result) / norm(result) < tol
        @test LinearOperators.storage_type(op) <: CuArray
        @test LinearOperators.storage_type(normal) <: CuArray
        @test_throws ArgumentError normalOperator(op, fill(Complex{T}(1, 1), ns))
        @test_throws ArgumentError normalOperator(op, fill(-one(T), ns))
        if previous !== nothing
            @test norm(result - previous) / norm(previous) < 2tol
        end
        previous = result

        close(op)
        @test close(op) === nothing
        @test_throws ArgumentError normalOperator(op)
        @test_throws ArgumentError mul!(similar(xgpu), normal, xgpu)
    end
    return nothing
end

@testset "Explicit GPU independent FP64 reference" begin
    if CUDA.functional()
        CUDA.device!(0)
        CUDA.allowscalar(false)
        CUDA.math_mode!(CUDA.PEDANTIC_MATH)
        for T in (Float32, Float64)
            test_explicit_gpu_case(T, (5, 4, 1), 9, 3)
            test_explicit_gpu_case(T, (4, 3, 2), 16, 33)
            test_explicit_gpu_case(T, (4, 5, 1), 16, 5)
            test_explicit_gpu_case(T, (3, 4, 2), 9, 33)
        end
        grid = Grid(2, 2, 1, 0.01f0, 0.01f0, 0.01f0)
        kspha = zeros(Float32, 9, 3)
        times = zeros(Float32, 3)
        op = HighOrderExplicitOp(grid, kspha, times; implementation=:kernel,
            gpus=[0], backend=:blocked, block_size=2)
        x = CUDA.ones(ComplexF32, 4)
        @test Array(op * x) ≈ fill(2f0, 3)
        weights = CuArray(Float32[1, 2, 3])
        normal = normalOperator(op, weights)
        unit = normalOperator(op)
        diagonals = [ref.value for ref in op.gpu_operator.state.normal_diagonals]
        @test length(diagonals) == 2
        @test Array(normal * x) ≈ fill(6f0, 4)
        @test Array(unit * x) ≈ fill(3f0, 4)
        close(op)
        @test isempty(op.gpu_operator.state.normal_diagonals)
        for diagonal in diagonals
            @test_throws ArgumentError CUDA.device(diagonal)
        end
        @test Array(weights) == Float32[1, 2, 3]
        @test_throws ArgumentError mul!(similar(x), normal, x)

        # LinearOperators shares both scratch handles on a square operator.
        square = HighOrderExplicitOp(grid, zeros(Float32, size(kspha, 1), 4), zeros(Float32, 4);
            implementation=:kernel, gpus=[0], backend=:blocked, block_size=2)
        scratch = try
            mul!(copy(x), square, x, 1f0, 1f0)
            @test square.Mv === square.Mtu && length(square.Mv) == 4
            square.Mv
        finally
            close(square)
        end
        @test_throws ArgumentError CUDA.device(scratch)
        @test close(square) === nothing

        # A failed allocation sequence owns only the registered handles.
        partial = CuArray[]
        @test_throws "setup failed" HighOrderMRI.with_worker_buffers() do own
            push!(partial, own(view(weights, :)), own(similar(x)))
            error("setup failed")
        end
        @test length(partial) == 2
        for buffer in partial
            @test_throws ArgumentError CUDA.device(buffer)
        end
        @test Array(weights) == Float32[1, 2, 3]
        @test_throws ArgumentError HighOrderExplicitOp(grid, kspha, times; implementation=:kernel, gpus=[999])
    else
        @test_skip "CUDA is not functional"
    end
end


@testset "Bounded explicit phase cache" begin
    if CUDA.functional()
        CUDA.device!(0)
        CUDA.math_mode!(CUDA.PEDANTIC_MATH)
        multi_gpu = length(collect(CUDA.devices())) >= 2
        for T in (Float32, Float64), nTerm in (9, 16), nCha in (3, 33)
            rng = MersenneTwister(551 + nTerm + nCha)
            grid = Grid(4, 3, 2, T(0.03), T(0.02), T(0.01))
            kspha = randn(rng, T, nTerm, 11)
            times = T.(range(0.001, 0.03; length=11))
            fieldmap = randn(rng, T, 4, 3, 2) .* T(31)
            csm = randn(rng, Complex{T}, 4, 3, 2, nCha)
            mask = trues(4, 3, 2)
            mask[1] = mask[13] = false
            x = randn(rng, Complex{T}, 24)
            y = randn(rng, Complex{T}, 11 * nCha)
            w = randn(rng, Complex{T}, 11 * nCha)
            A = explicit_reference_matrix(grid, kspha, times, fieldmap, csm, mask)
            D = abs2.(ComplexF64.(w))
            expected_forward = A * x
            expected_adjoint = A' * y
            expected_normal = A' * (D .* expected_forward)
            expected_rhs = A' * (D .* y)
            tol = T === Float32 ? 3e-5 : 2e-12
            xgpu, ygpu = CuArray(x), CuArray(y)
            bytes_per_row = sizeof(Complex{T}) * count(mask)
            kwargs = (; implementation=:kernel, fieldmap, csm, mask, backend=:blocked, block_size=4)

            for phase_backend in (:kernel, :gemm), budget_rows in (0, 3, 4, 8, 12)
                budget = bytes_per_row * budget_rows
                op = HighOrderExplicitOp(grid, kspha, times; kwargs..., phase_backend, phase_cache_bytes=budget)
                cache = op.gpu_operator.state.phase_cache
                @test sizeof(cache) <= budget
                @test size(cache, 1) == min(11, 4 * (budget_rows ÷ 4))
                before = Array(cache)

                forward = Array(op * xgpu)
                backward = Array(op' * ygpu)
                normal = normalOperator(op, T.(D))
                output = Array(normal * xgpu)
                rhs = Array(op' * CuArray(Complex{T}.(D .* y)))
                @test norm(forward - expected_forward) / norm(expected_forward) < tol
                @test norm(backward - expected_adjoint) / norm(expected_adjoint) < tol
                @test norm(output - expected_normal) / norm(expected_normal) < tol
                @test norm(rhs - expected_rhs) / norm(expected_rhs) < tol
                @test norm(Array(normal * (2xgpu)) - 2output) / norm(output) < 2tol
                @test iszero(norm(Array(normal * zero(xgpu))))
                @test Array(op.gpu_operator.state.phase_cache) == before
                @test all(iszero, output[.!vec(mask)])
                close(op)
            end

            if multi_gpu
                budget = bytes_per_row * 4
                op = HighOrderExplicitOp(grid, kspha, times; kwargs...,
                    gpus=[0, 1], phase_backend=:gemm, phase_cache_bytes=budget)
                output = Array(normalOperator(op, T.(D)) * xgpu)
                @test norm(output - expected_normal) / norm(expected_normal) < tol
                @test all(shard -> sizeof(shard.op.state.phase_cache) <= budget, op.gpu_operator.state.shards)
                close(op)
            end
        end

        grid = Grid(2, 2, 1, 0.01f0, 0.01f0, 0.01f0)
        K = zeros(Float32, 9, 3)
        times = zeros(Float32, 3)
        @test_throws ArgumentError HighOrderExplicitOp(grid, K, times;
            implementation=:kernel, backend=:blocked, phase_cache_bytes=-1)
        for backend in (:direct, :cached)
            @test_throws ArgumentError HighOrderExplicitOp(grid, K, times;
                implementation=:kernel, backend, phase_cache_bytes=1)
        end
    else
        @test_skip "CUDA is not functional"
    end
end
