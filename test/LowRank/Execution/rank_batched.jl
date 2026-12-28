@testset "Four-coil rank schedule" begin
    plan = HighOrderMRI.rank_batch_schedule
    p = plan(14, 32, 5)
    @test p.batches == [1:2, 3:4, 5:6, 7:8]
    @test p.shared == [6, 6, 6, 5]
    for (nr, nc, nw) in ((6, 12, 3), (14, 32, 2), (31, 32, 5))
        layout = plan(nr, nc, nw)
        @test length(layout.batches) == length(layout.shared) == nw-1
        @test reduce(vcat, layout.batches) == 1:(nc÷4)
        @test all(r -> 0 <= r <= nr, layout.shared)
    end
    @test_throws ArgumentError plan(14, 32, 1)
    @test_throws ArgumentError plan(2, 32, 3)
    @test_throws ArgumentError plan(14, 8, 4)
    @test_throws ArgumentError plan(14, 31, 5)

    options = (; fft=:vkfft_pruned, schedule=:coil_rank_batched, coefficient_cache_bytes=1<<30,
        native_ptx=@__FILE__, vkfft_library=@__FILE__)
    validate = HighOrderMRI.validate_highorder_normal_options
    @test isnothing(validate(:standard, options, :rank))
    @test_throws ArgumentError validate(:batched, options, :channel)
    @test_throws ArgumentError validate(:standard, (; options..., coefficient_cache_bytes=0), :rank)
    @test_throws ArgumentError validate(:standard, (; options..., schedule=:coil_rank), :rank)
end


if CUDA.functional()
    @testset "Four-coil map uploads with uneven peer batches" begin
        layout = HighOrderMRI.rank_batch_schedule(14, 20, 4)
        csm = randn(Xoshiro(4318), ComplexF32, 17, 20)
        coils = ([1:4; 9:12; 17:20], 1:8, 9:16, 17:20)
        for (i, columns) in enumerate(coils)
            maps = HighOrderMRI.rank_batch_csm(csm, layout, i)
            try
                @test Array(maps) == csm[:, columns]
            finally
                CUDA.unsafe_free!(maps)
            end
        end
    end
end


# Keep the plan pending until the workers finish uploading, independent of task timing.
struct FailedRankPlans end
Base.istaskdone(::FailedRankPlans) = false
Base.fetch(::FailedRankPlans) = error("plan failed after upload")

struct RankUploadProbe <: AbstractVector{UInt8}
    payload :: Vector{UInt8}
    gpus    :: Vector{Int}
    copies  :: Vector{CuVector{UInt8}}
end
Base.size(p::RankUploadProbe) = size(p.payload)
Base.getindex(p::RankUploadProbe, i::Int) = p.payload[i]

function Base.copyto!(dst::CuVector{UInt8}, i::Int, src::RankUploadProbe, j::Int, n::Int)
    copyto!(dst, i, src.payload, j, n)
    src.copies[findfirst(==(CUDA.deviceid(CUDA.device())), src.gpus)] = dst
    return dst
end


function test_failed_rank_upload(op, gpus, options, weights)
    @testset "Rank upload cleanup, early=$early" for early in (true, false)
        copies = Vector{CuVector{UInt8}}(undef, length(gpus))
        probe = RankUploadProbe(op.basis.payload, gpus, copies)
        basis = HighOrderMRI.PackedSpatialBasis{Float32}(probe, op.basis.scales, size(op.basis)...)
        selected = early ? options : merge(options, (; coefficient_cache_bytes=1))
        parent = HighOrderMRI.rank_shared_operator(op.q, basis, op.csm, op.mask_idx,
            op.nfft_traj, op.grid_size, op.L; gpus, sample_batch_size=length(weights), options=selected)
        try
            if early
                @test_throws "plan failed after upload" HighOrderMRI.RankSharedNormalOp(
                    parent; pending=FailedRankPlans())
            else
                @test_throws HighOrderMRI.DistributedGPUWorkerError normalOperator(parent, weights)
            end
            # Each GPU writes its own slot. The references keep GC from releasing the copies.
            for i in eachindex(gpus)
                @test isassigned(copies, i)
                @test_throws ArgumentError pointer(copies[i])
            end
        finally
            close(parent)
        end
    end
end


function test_rank_batched()
    devices = test_gpus("0,1,2")
    if length(devices) < 2
        @test_skip length(devices) >= 2
        return
    end
    options = (; fft=:vkfft_pruned, schedule=:coil_rank_batched, coefficient_cache_bytes=1<<24,
        native_ptx=ENV["HIGHORDERMRI_NATIVE_PTX"], vkfft_library=ENV["HIGHORDERMRI_VKFFT_LIBRARY"])
    ptx = read(options.native_ptx, String)
    for kernel in ("native_gather_u9_4_q", "native_spread_coeffs_4_q")
        occursin(kernel, ptx) || error("Missing $kernel in $(options.native_ptx). Rebuild with deps/pruned_fft/build.sh.")
    end
    previous = AbstractNFFTs.active_backend()
    try
        AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
        CUDA.device!(first(devices))
        rng = Xoshiro(4318)
        dims = (17, 16, 15)
        ns, nd = 151, 3
        nt = ns*nd
        grid = Grid(dims..., 0.001f0, 0.001f0, 0.001f0)
        k = 0.01f0 .* randn(rng, Float32, 9, ns, nd)
        k[2:4, :, :] .= 1000f0 .* (rand(rng, Float32, 3, ns, nd) .- 0.5f0)
        k[2:4, 1:17, :] .= 0
        k[5:9, :, :] .= 12f0 .* randn(rng, Float32, 5, ns, nd)
        times = reshape(collect(range(0f0, 0.003f0; length=nt)), ns, nd)
        mask = trues(dims)
        mask[1:13:end] .= false
        fieldmap = reshape(collect(range(-75f0, 75f0; length=prod(dims))), dims)
        @testset "Temporary rank plan" begin
            nodes = reshape(k[2:4, :, :] ./ 1000f0, 3, nt)
            plan = HighOrderMRI.rank_worker_plan(nodes, dims, true)
            p = plan.p
            coords = p.points
            @test all(d -> Array(coords[d]) == nodes[d, :], 1:3)
            HighOrderMRI.release_rank_batch_plan!(plan)
            for a in (p.data.us..., coords..., p.index_map..., p.blocks.pointperm)
                @test_throws ArgumentError pointer(a)
            end
        end
        x = CuArray(randn(rng, ComplexF32, prod(dims)))
        w = ComplexF32.(rand(rng, -16:16, nt) ./ 16, rand(rng, -16:16, nt) ./ 16)
        w[1:7:end] .= 0
        @testset "$storage" for storage in (:dense, :packed24)
            nr, nc, nw, distribution = storage === :dense ? (6, 12, 3, :rank) : (14, 32, 5, :auto)
            gpus = devices[1:min(nw, length(devices))]
            csm = randn(rng, ComplexF32, dims..., nc)
            data = randn(rng, ComplexF32, nt*nc)
            weights = repeat(abs2.(w), nc)
            report = Ref{Any}()
            build(; kwargs...) = HighOrderLowRankOp(grid, k, times; fieldmap, mask, csm, gpus, arrayType=CuArray,
                method=:direct_shared, strategy=:global, policy=:weighted_cur, epsilon_H=0.01, joint_basis_report=report,
                adaptive_options=(; time_samples=112, space_samples=144, fixed_rank=nr, spatial_storage=storage, kwargs...),
                normal_distribution=distribution, normal_sample_batch_size=nt, normal_options=options)
            op = build()
            @test report[].deployment.temporal.shard_resident == (storage === :packed24)
            @test report[].deployment.spatial.shard_resident == (storage === :packed24)
            ref = nothing
            try
                # The full-grid reference uses exactly the same rounded factors.
                ref = HighOrderMRI.rank_shared_operator(op.q, op.basis, op.csm, op.mask_idx,
                    op.nfft_traj, dims, op.L; gpus, sample_batch_size=nt)
                backend = op.normal_backend
                @test backend.distribution === :rank
                if storage === :dense
                    @test isnothing(backend.operator)
                    mktemp() do path, io
                        # Load a valid module, then fail lookup of the second kernel.
                        write(io, replace(ptx, "native_spread_coeffs_4_q" => "missing_spread_coeffs_4_q"))
                        close(io)
                        for invalid in ((; coefficient_cache_bytes=1), (; native_ptx=@__FILE__), (; native_ptx=path))
                            backend.options = merge(options, invalid)
                            @test_throws HighOrderMRI.DistributedGPUWorkerError normalOperator(op, abs2.(w))
                            @test isnothing(backend.operator)
                        end
                    end
                    backend.options = options
                else
                    @test !isnothing(backend.operator)
                    state = backend.operator.state
                    layout = state.schedule
                    ranks = [s.ranks for s in state.shards]
                    @test HighOrderMRI.rank_batch_upload_fits(op, gpus, ranks, layout)
                    for (i, shard) in enumerate(state.shards)
                        CUDA.device!(gpus[i]) do
                            groups = i == 1 ? first.(layout.batches) : layout.batches[i-1]
                            coils = reduce(vcat, (4j-3:4j for j in groups))
                            @test Array(shard.csm) == op.csm[:, coils]
                            @test Array(shard.q) == op.q[:, ranks[i]]
                            @test Array(shard.basis.payload) == op.basis.payload[1:6op.nVox*length(ranks[i])]
                            @test Array(shard.basis.scales) == op.basis.scales[:, ranks[i]]
                        end
                    end

                    # A failed preparation must leave the audited host master usable.
                    failure = Threads.@spawn error("plan failed")
                    @test_throws TaskFailedException HighOrderMRI.RankSharedNormalOp(op; pending=failure)
                    test_failed_rank_upload(op, gpus, options, abs2.(w))
                    # Fail just one bind after all plans have finished. Successful
                    # workers release their shards, the constructor owns the rest.
                    caches = Ref{Any}()
                    @test_throws HighOrderMRI.DistributedGPUWorkerError HighOrderMRI.with_rank_plans(
                        op.nfft_traj, op.mask_idx, dims, gpus, length(gpus), options) do pending
                        plans = fetch(pending)
                        caches[] = collect(plans)
                        plans[2] = merge(plans[2], (; batch=nothing))
                        try
                            HighOrderMRI.RankSharedNormalOp(op; grids=plans)
                        finally
                            @test findall(!isnothing, plans) == [2]
                        end
                    end
                    @test all(c -> c.execution.released && isempty(c.buffers), caches[])
                    lazy = build(max_memory_bytes=1 << 30)
                    try
                        @test isnothing(lazy.normal_backend.operator)
                        @test !report[].deployment.temporal.shard_resident
                        @test !report[].deployment.spatial.shard_resident
                        @test op.q == lazy.q
                        @test op.basis.payload == lazy.basis.payload
                        @test op.basis.scales == lazy.basis.scales
                        @test op.csm == lazy.csm
                        @test op.mask_idx == lazy.mask_idx
                        @test op.nfft_traj == lazy.nfft_traj
                    finally
                        close(lazy)
                    end

                    @test isnothing(HighOrderMRI.with_rank_plans(identity, op.nfft_traj,
                        op.mask_idx, dims, gpus, 2, options; host_slack=0))

                    # Reject the basis after both the FFT plans and pinned buffers are ready.
                    resources = Ref{Any}()
                    @test_throws "rejected basis" HighOrderMRI.with_rank_plans(
                        op.nfft_traj, op.mask_idx, dims, gpus, 2, options) do pending
                        plans = fetch(pending)
                        pipe = plans.pipeline
                        @test sum(sizeof, pipe.partial) + sum(sizeof, pipe.images) ==
                            HighOrderMRI.rank_batch_host_bytes(2, op.nVox, nt)
                        resources[] = (plans.pipeline, [p.execution for p in plans])
                        error("rejected basis")
                    end
                    pipe, executions = resources[]
                    @test all(isempty, (pipe.buffers, pipe.partial, pipe.images, pipe.workers))
                    @test all(w -> w.released && w.fft.handle == C_NULL, executions)
                end

                forward = Array(op*x)
                expected = Array(ref*x)
                backward = Array(op'*CuArray(data))
                @test forward ≈ expected rtol=1f-5
                @test backward ≈ Array(ref'*CuArray(data)) rtol=1f-5
                @test all(iszero, backward[.!vec(mask)])
                @test abs(dot(forward, data) - dot(Array(x), backward)) <
                    1f-5 * (norm(forward)*norm(data) + norm(x)*norm(backward))
                normal = normalOperator(op, abs2.(w))
                state = backend.operator.state
                @test state.schedule == HighOrderMRI.rank_batch_schedule(nr, nc, length(gpus))
                @test state.host_input === first(state.pipeline.images)
                @test all(i -> state.host_outputs[i] === state.pipeline.images[i+1], eachindex(state.host_outputs))
                rhs = similar(x)
                HighOrderMRI.rank_shared_adjoint!(rhs, op, data; weighted_rhs=true)
                @test Array(rhs) ≈ Array(ref'*CuArray(weights .* data)) rtol=1f-5
                actual = normal*x
                @test actual ≈ ref'*CuArray(weights .* expected) rtol=1f-5
                @test dot(x, actual) ≈ sum(weights .* abs2.(expected)) rtol=1f-5
                @test real(dot(x, actual)) > 0
                @test all(iszero, Array(op*zero(x)))
                @test Array(op'*CuArray(data)) ≈ backward rtol=1f-5

                if storage === :packed24
                    params = Dict{Symbol,Any}(:solver=>HighOrderMRI.CGNR, :iterations=>3,
                        :reg=>HighOrderMRI.L2Regularization(0.05f0), :reconSize=>dims)
                    host = reshape(copy(data), nt, nc)
                    image = recon_HOOp(op, host, w, params; release_backend=false)
                    gpu_image = recon_HOOp(op, CuArray(host), CuArray(w), params; release_backend=false)
                    @test vec(host) == data
                    @test image ≈ gpu_image rtol=1f-5
                    @test image ≈ recon_HOOp(ref, CuArray(host), CuArray(w), params) rtol=1f-5
                end
                # Keep every handle alive so a GC cannot make this test pass.
                workspaces = [s.execution for s in state.shards]
                buffers = [a for ws in workspaces for a in ws.buffers if !isempty(a)]
                tasks = [worker.task for worker in state.workers]
                if storage === :packed24
                    # Lose a worker before close. Its shard still owns a
                    # native plan and buffers on the original device.
                    close(state.workers[2].jobs)
                    wait(tasks[2])
                    @test_throws InvalidStateException normal*x
                    @test all(w -> !isready(w.results), state.workers)
                end
                CUDA.device!(last(gpus))
                close(op)
                close(op)
                @test state.released && all(istaskdone, tasks)
                @test isnothing(backend.operator)
                @test_throws ErrorException normal*x
                @test all(ws -> ws.execution.released && ws.execution.fft.handle == C_NULL &&
                    isempty(ws.buffers), workspaces)
                @test !isempty(buffers)
                for a in buffers
                    @test_throws ArgumentError pointer(a)
                end

                # Recreate the backend from the unchanged host master.
                CUDA.device!(first(gpus))
                rebuilt = normalOperator(op, abs2.(w))
                @test rebuilt*x ≈ actual rtol=1f-5
                @test Array(op'*CuArray(data)) ≈ backward rtol=1f-5
                close(op)
                @test isnothing(backend.operator)
            finally
                close(op)
                isnothing(ref) || close(ref)
                CUDA.device!(first(gpus))
            end
        end
    finally
        AbstractNFFTs.set_active_backend!(previous)
        CUDA.device!(first(devices))
    end
end


@testset "Four-coil rank-sharded pruned CUDA execution" begin
    test_enabled("PRUNED_NORMAL") && test_rank_batched()
end


if !isnothing(Base.get_extension(HighOrderMRI, :HighOrderMRINonuniformFFTsExt))
    @testset "Four-coil pruned point lists" begin
        ext = Base.get_extension(HighOrderMRI, :HighOrderMRINonuniformFFTsExt)
        for dims in ((12, 16, 20), (12, 15, 20), (8, 12, 16))
            starts = vcat(Int32[0 1 2; 3 4 5; 6 7 8; 9 10 11], fill(Int32(6), 257, 3),
                Int32[dims[d]+i for i in -2:1, d in 1:3])
            ids, chunks = ext.output_point_lists(starts, dims, 3)
            origins = ext.pruned_output_origins(starts, dims, ids, chunks)
            @test ext.pruned_output_point_lists(starts, dims) == (ids, chunks, origins)
        end
        @test_throws ArgumentError ext.pruned_output_point_lists(Int32[0 17 1], (12, 12, 12))
    end
end
