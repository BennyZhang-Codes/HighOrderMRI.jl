function test_channel_pruned(; cooperative=false)
    gpus = test_gpus("0,1,2")
    if length(gpus) < 2
        @test_skip length(gpus) >= 2
        return
    end
    options = (; fft=:vkfft_pruned, channel_storage=:local,
        native_ptx=ENV["HIGHORDERMRI_NATIVE_PTX"], vkfft_library=ENV["HIGHORDERMRI_VKFFT_LIBRARY"])
    cooperative && (options = merge(options, (; gather=:cooperative)))
    previous = AbstractNFFTs.active_backend()
    try
        AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
        CUDA.device!(first(gpus))
        rng = Random.Xoshiro(8176)
        dims = (17, 16, 15)
        ns, nd, nc = 151, 3, 7
        nt = ns*nd
        grid = Grid(dims..., 0.001f0, 0.001f0, 0.001f0)
        k = 0.01f0 .* randn(rng, Float32, 9, ns, nd)
        k[2:4, :, :] .= 1000f0 .* (rand(rng, Float32, 3, ns, nd) .- 0.5f0)
        k[2:4, 1:87, :] .= 0  # More than 256 samples in the centre bin.
        times = reshape(collect(range(0f0, 0.003f0; length=nt)), ns, nd)
        mask = trues(dims)
        mask[1:13:end] .= false
        fieldmap = reshape(collect(range(-75f0, 75f0; length=prod(dims))), dims)
        csm = randn(rng, ComplexF32, dims..., nc)
        x = CuArray(randn(rng, ComplexF32, prod(dims)))
        data = randn(rng, ComplexF32, nt*nc)
        w = ComplexF32.(rand(rng, -16:16, nt) ./ 16, rand(rng, -16:16, nt) ./ 16)
        w[1:7:end] .= 0
        weights2 = abs2.(w)
        repeated = repeat(weights2, nc)
        @testset "$storage" for storage in (:dense, :packed24)
            # Two workers give one full batch and a three-coil tail.
            devices = storage === :dense ? gpus[1:2] : gpus
            selected = merge(options, (; coefficient_cache_bytes=storage === :dense ? 0 : 1<<30))
            op = HighOrderLowRankOp(grid, k, times; fieldmap, mask, csm, gpus=devices, arrayType=CuArray,
                method=:direct_shared, strategy=:global, policy=:weighted_cur, epsilon_H=0.01,
                adaptive_options=(; time_samples=48, space_samples=64, fixed_rank=6, spatial_storage=storage),
                normal_distribution=:channel, normal_method=:batched, normal_coil_batch_size=4,
                normal_options=selected)
            # Full-grid NUFFTs with the same rounded factors and folded phase.
            ref = HighOrderMRI.rank_shared_operator(op.q, op.basis, op.csm, op.mask_idx,
                op.nfft_traj, dims, op.L; gpus=devices, sample_batch_size=nt)
            backend = op.normal_backend
            try
                @test backend.operator === nothing && op.nfftplan === nothing
                @test isempty(op.workspace.grid_flat_prod) && isempty(op.workspace.grid_flat_ctprod)
                @test op.q isa Matrix && op.csm isa Matrix && op.mask_idx isa Vector
                if storage === :packed24
                    @test op.basis isa HighOrderMRI.PackedSpatialBasis
                    @test op.basis.payload isa Vector && op.basis.scales isa Matrix
                    mktemp() do path, io
                        write(io, "invalid PTX for channel setup cleanup test\n")
                        close(io)
                        backend.options = merge(selected, (; native_ptx=path))
                        @test_throws HighOrderMRI.DistributedGPUWorkerError normalOperator(op, weights2)
                        @test backend.operator === nothing && backend.weights2 === nothing
                    end
                    @test !any(p -> occursin(basename(options.vkfft_library), p), Libdl.dllist())
                    backend.options = selected

                    # Fail on the last worker after the other workers bound their plans.
                    maps = op.csm
                    op.csm = maps[:, 1:end-1]
                    failure = try
                        normalOperator(op, weights2)
                    catch err
                        err
                    finally
                        op.csm = maps
                    end
                    @test failure isa HighOrderMRI.DistributedGPUWorkerError
                    @test failure.phase === :normal_operator_setup
                    @test failure.worker_index == min(length(devices), nc)
                    @test backend.operator === nothing && backend.weights2 === nothing
                    @test !any(p -> occursin(basename(options.vkfft_library), p), Libdl.dllist())
                else
                    @test op.basis isa Matrix
                end

                # A bare forward initializes workers without fixing normal weights.
                forward = Array(op*x)
                expected = Array(ref*x)
                @test forward ≈ expected rtol=1f-5
                @test op*Array(x) ≈ expected rtol=1f-5
                @test Array(op'*(op*x)) ≈ Array(ref'*CuArray(expected)) rtol=1f-5
                adjoint_host = zeros(ComplexF32, length(x))
                mul!(adjoint_host, op', data)
                @test adjoint_host ≈ Array(ref'*CuArray(data)) rtol=1f-5
                signal_view = @view zeros(ComplexF32, 2length(data))[1:2:end]
                image_view = @view zeros(ComplexF32, 2length(x))[1:2:end]
                mul!(signal_view, op, x)
                @test signal_view ≈ expected rtol=1f-5
                signal_view .= data
                mul!(image_view, op', signal_view)
                @test image_view ≈ adjoint_host rtol=1f-5
                state = backend.operator.state
                @test length(state.shards) == min(length(devices), nc)
                @test reduce(vcat, [s.channels for s in state.shards]) == 1:nc
                @test all(s -> size(s.csm, 2) < nc && s.batched_workspace.csm === s.csm, state.shards)
                if storage === :packed24
                    @test all(s -> s.basis isa HighOrderMRI.PackedSpatialBasis &&
                        s.basis.payload isa CuVector && s.basis.scales isa CuMatrix, state.shards)
                else
                    @test all(s -> s.basis isa CuMatrix, state.shards)
                end
                local_maps = Vector{Bool}(undef, length(state.workers))
                HighOrderMRI.run_on_workers!(local_maps, state.workers) do i
                    s = state.shards[i]
                    CUDA.deviceid(CUDA.device(s.csm)) == devices[i] &&
                        Array(s.csm) == op.csm[:, s.channels]
                end
                @test all(local_maps)
                executions = [s.batched_workspace.execution for s in state.shards]
                if cooperative
                    @test all(e -> size(e.point_table.records) == (20, nt), executions)
                    tiles = Array(first(executions).point_table.tiles)
                    @test maximum(t -> t[2]-t[1], tiles) == 256
                    @test sum(t -> t[2]-t[1], tiles) == nt
                end

                CUDA.device!(last(devices))
                normal = normalOperator(op, weights2)
                @test CUDA.deviceid(CUDA.device()) == first(devices)
                @test backend.operator.state === state
                @test all(a -> a isa CuVector && CUDA.deviceid(CUDA.device(a)) == first(devices),
                    (op.Mv, normal.Mv, backend.operator.Mv, state.primary_input, state.primary_sum))
                actual = normal*x
                oracle = ref'*CuArray(repeated .* expected)
                @test actual ≈ oracle rtol=1f-5
                @test all(iszero, Array(actual)[.!vec(mask)])
                @test dot(x, actual) ≈ sum(repeated .* abs2.(forward)) rtol=1f-5
                @test real(dot(x, actual)) > 0

                # The normal's weights must not leak into either adjoint.
                backward = Array(op'*CuArray(data))
                @test backward ≈ Array(ref'*CuArray(data)) rtol=1f-5
                @test all(iszero, backward[.!vec(mask)])
                @test abs(dot(forward, data) - dot(Array(x), backward)) <
                    1f-5 * (norm(forward)*norm(data) + norm(x)*norm(backward))
                rhs = similar(x)
                mul!(rhs, op', repeated .* data)
                expected_rhs = ref'*CuArray(repeated .* data)
                @test rhs ≈ expected_rhs rtol=1f-5
                W = WeightingOp(ComplexF32; weights=CuArray(w), rep=nc)
                E = W ∘ op
                @test E'*CuArray(repeat(w, nc) .* data) ≈ expected_rhs rtol=1f-5
                @test normalOperator(E)*x ≈ oracle rtol=1f-5

                masked = CuArray(Array(x)[vec(mask)])
                out = similar(masked)
                signal = similar(data)
                HighOrderMRI.prod!(signal, op, masked)
                @test signal ≈ expected rtol=1f-5
                HighOrderMRI.ctprod!(out, op, data)
                @test Array(out) ≈ backward[vec(mask)] rtol=1f-5
                HighOrderMRI.multi_gpu_normal_prod!(out, state, masked)
                @test Array(out) ≈ Array(oracle)[vec(mask)] rtol=1f-5

                if storage === :packed24
                    params = Dict{Symbol,Any}(:solver=>HighOrderMRI.CGNR, :iterations=>3,
                        :reg=>HighOrderMRI.L2Regularization(0.05f0), :reconSize=>dims)
                    host = reshape(copy(data), nt, nc)
                    nonzero = merge(params, Dict(:x0 => 1))
                    @test_throws ArgumentError recon_HOOp(op, host, w, nonzero; release_backend=false)
                    image = recon_HOOp(op, host, w, params; release_backend=false)
                    @test vec(host) == data
                    @test backend.operator.state === state
                    gpu_data, gpu_weights = CuArray(host), CuArray(w)
                    CUDA.device!(last(devices))
                    gpu_image = recon_HOOp(op, gpu_data, gpu_weights, params; release_backend=false)
                    @test CUDA.deviceid(CUDA.device()) == first(devices)
                    @test image ≈ gpu_image rtol=1f-5
                    @test_throws DimensionMismatch recon_HOOp(op, host, w[2:end], params; release_backend=false)
                end
                zeros2 = zeros(Float32, nt)
                @test_throws ArgumentError normalOperator(op, zeros2)
                @test normal*x ≈ oracle rtol=1f-5
                tasks = [worker.task for worker in state.workers]
                close(normal)
                @test !state.released
                CUDA.device!(last(devices))
                close(op)
                @test state.mask_host === nothing && isempty(state.host_outputs)
                close(op)
                @test state.released && backend.operator === nothing && backend.weights2 === nothing
                @test all(istaskdone, tasks)
                @test all(e -> e.released && e.fft.handle == C_NULL && e.fft.library == C_NULL, executions)
                @test_throws ErrorException normal*x
                @test iszero(norm(normalOperator(op, zeros2)*x))
                @test Array(op*x) ≈ expected rtol=1f-5
                mul!(rhs, op', data)
                @test Array(rhs) ≈ backward rtol=1f-5
                if storage === :packed24
                    close(op)
                    # Encoding-only factors can be complex or zero.
                    factors = circshift(w, 1)
                    host_image = recon_HOOp(op, host, w, params; encoding_weights=factors)
                    device_image = recon_HOOp(op, gpu_data, gpu_weights, params;
                        encoding_weights=CuArray(factors))
                    @test host_image ≈ device_image rtol=1f-5
                    @test vec(host) == data
                end
            finally
                close(op)
                close(ref)
            end
        end
    finally
        AbstractNFFTs.set_active_backend!(previous)
        CUDA.device!(first(gpus))
    end
end

if test_enabled("PRUNED_NORMAL")
    @testset "channel-local pruned CUDA execution" begin
        @testset "native gather" test_channel_pruned()
        @testset "cooperative gather" test_channel_pruned(; cooperative=true)
    end
end
