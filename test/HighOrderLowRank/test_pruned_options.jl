@testset "optional normal execution configuration" begin
    @test isempty(HighOrderMRI.HighOrderNormalBackend(:single,[0],false,nothing,nothing).options)
    @test isempty(HighOrderMRI.HighOrderNormalBackend(:channel,[0,1],false,nothing,nothing,100,0,:batched,8).options)
    @test HighOrderMRI.validate_highorder_normal_options(:standard,(;)) === nothing
    @test HighOrderMRI.validate_highorder_normal_options(:batched,(fft=:cufft,)) === nothing
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard,(fft=:vkfft_pruned,))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched,(fft=:unknown,))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched,(unknown=true,))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched,(fft=:vkfft_pruned,))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched,(fft=:cufft,coefficient_cache_bytes=0))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched,(native_ptx="unused.ptx",))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched,(vkfft_library="unused.so",))
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched,(coefficient_cache_bytes=0,))
    # Option parsing checks paths without loading native code on CPU.
    rank = (; fft=:vkfft_pruned, native_ptx=@__FILE__, vkfft_library=@__FILE__)
    @test HighOrderMRI.validate_highorder_normal_options(:standard, rank, :rank) === nothing
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard, rank, :channel)
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard, (; fft=:cufft), :rank)
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard, (; fft=:vkfft_pruned), :rank)
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard,
        merge(rank, (; coefficient_cache_bytes=1)), :rank)
    for schedule in (:balanced, :coil_rank, :coil_rank_compact)
        opt = (; rank..., schedule)
        @test HighOrderMRI.validate_highorder_normal_options(:standard, opt, :rank) === nothing
        @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:batched, opt, :channel)
    end
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard,
        (; rank..., schedule=:unknown), :rank)
    @test_throws ArgumentError HighOrderMRI.validate_highorder_normal_options(:standard,
        (; schedule=:balanced), :rank)
    dims = (16, 16, 12)
    @test HighOrderMRI.validate_rank_pruned(Float32, dims, 101, 101) === nothing
    @test_throws ArgumentError HighOrderMRI.validate_rank_pruned(Float32, dims, 101, 100)
    @test_throws ArgumentError HighOrderMRI.validate_rank_pruned(Float32, (16, 16), 101, 101)
    @test_throws ArgumentError HighOrderMRI.validate_rank_pruned(Float32, (16, 16, 1), 101, 101)
    @test_throws ArgumentError HighOrderMRI.validate_rank_pruned(Float64, dims, 101, 101)

    opts = (; fft=:vkfft_pruned, native_ptx=@__FILE__, vkfft_library=@__FILE__, channel_storage=:local)
    @test_throws ArgumentError HighOrderMRI.prepare_highorder_batched_workspace(
        nothing, 101, Int32[], dims, 4; options=opts)
    validate = HighOrderMRI.validate_highorder_normal_options
    @test validate(:batched, opts, :channel, 4) === nothing
    @test_throws ArgumentError validate(:batched, opts, :single, 4)
    @test_throws ArgumentError validate(:standard, opts, :rank, 4)
    @test_throws ArgumentError validate(:batched, (; opts..., channel_storage=:invalid), :channel, 4)
    @test_throws ArgumentError validate(:batched, (; opts..., fft=:cufft), :channel, 4)
    @test_throws ArgumentError validate(:batched, (; opts..., gather=:invalid), :channel, 4)
    cooperative = (; opts..., gather=:cooperative)
    @test validate(:batched, cooperative, :channel, 4) === nothing
    @test_throws ArgumentError validate(:batched, cooperative, :channel, 8)
    @test_throws ArgumentError validate(:batched, Base.structdiff(cooperative, (; channel_storage=:local)), :channel, 4)
end
