function packed_spatial_golden_fixture()
    limit = 8388607f0
    x = zeros(ComplexF32, 33, 2)
    x[1:8, 1] = ComplexF32[complex(limit, -limit), 0, 0.5+1.5im,
        2.5+3.5im, -0.5-1.5im, -2.5-3.5im, complex(limit, limit), complex(-limit, -limit)]
    x[32, 1], x[33, 1] = 1im, 0.125-0.5im
    x[1:6, 2] = ComplexF32[0.0037-0.0013im, -0.0037+0.0013im,
        1e-5-2e-5im, 1e-8+1e-9im, -1e-8-1e-9im, 0.00185+0.00065im]
    # Independent NumPy FP32 divisions/rint, frozen pack_rank.py lane order.
    # The first block includes exact half-integers, saturation and both signs;
    # the last block is a one-voxel tail, including an all-zero mode.
    first = "feffff000000ffff7fffff7fffff7f010080010080030080" *
        "ffff7ffdff7ffdff7ffbff7ffefffffeffff000000000000"
    second = "feffffeb065300000013f9ac8f5880df4e7f160080010080e8ff7ffdff7fffffbf897c96"
    payload = hex2bytes(first * repeat("ffff7fffff7f", 23) *
        "ffff7f000080ffff9f000000" * second * repeat("ffff7fffff7f", 27))
    scales = reshape(reinterpret(Float32, UInt32[0x3f800000, 0x33800001, 0x2ff27bb5, 0x3f800000]), 2, 2)
    return (; x, payload, scales)
end

function test_packed_spatial_storage(array_type)
    f = HighOrderMRI
    fixture = packed_spatial_golden_fixture()
    packed = f._packed_spatial_pack(array_type(fixture.x))
    try
        @test size(packed) == (33, 2)
        @test eltype(packed) === ComplexF32
        @test Array(packed.payload) == fixture.payload
        @test reinterpret(UInt32, vec(Array(packed.scales))) == reinterpret(UInt32, vec(fixture.scales))
        @test sizeof(eltype(packed.payload))*length(packed.payload)+sizeof(eltype(packed.scales))*length(packed.scales) == 6*33*2+4*2*2
        decoded = Array(f._packed_spatial_block(packed, 1:33))
        @test decoded[3:6, 1] == ComplexF32[0+2im, 2+4im, 0-2im, -2-4im]
        @test decoded[1, 1] == fixture.x[1, 1]
        @test decoded[33, 2] == 0
        @test maximum(abs, decoded[:, 2]-fixture.x[:, 2]) < 4e-10
        rows, ranks = [33, 1, 32, 3, 33], [2, 1, 2]
        @test Array(f._packed_spatial_block(packed, rows, ranks)) == decoded[rows, ranks]
        @test size(f._packed_spatial_block(packed, Int[])) == (0, 2)
        @test_throws BoundsError f._packed_spatial_block(packed, [0])
        @test_throws BoundsError f._packed_spatial_block(packed, [1], [3])

        widened = f._packed_spatial_as_type(Float64, packed)
        @test widened.payload === packed.payload && widened.scales === packed.scales
        @test Array(f._packed_spatial_block(widened, 1:33)) == ComplexF64.(decoded)
        @test eltype(widened) === ComplexF64

        copied = f._packed_spatial_rank_copy(packed, ranks, array_type)
        try
            @test copied.payload !== packed.payload
            @test Array(f._packed_spatial_block(copied, 1:33)) == decoded[:, ranks]
            @test Array(copied.payload) == vcat(fixture.payload[199:396], fixture.payload[1:198], fixture.payload[199:396])
        finally
            f._packed_spatial_release!(copied)
        end
        host_copy = f._packed_spatial_to_backend(packed, Array)
        @test host_copy.payload !== packed.payload
        @test host_copy.payload == fixture.payload
        @test host_copy[3, 1] == 2im
        @test_throws BoundsError host_copy[34, 1]

        # Nonzero mode offset and a partial final group of 32 voxels.
        source = f._packed_spatial_pack(reshape(ComplexF32.(1:260), 65, 4))
        bytes = reshape(source.payload, 6*65, 4)
        for modes in (2:4, Colon(), 1:0, [4, 1, 4])
            shard = f._packed_spatial_rank_copy(source, modes, array_type)
            try
                @test Array(shard.payload) == vec(bytes[:, modes])
                @test Array(shard.scales) == source.scales[:, modes]
            finally
                f._packed_spatial_release!(shard)
            end
        end
        @test_throws BoundsError f._packed_spatial_rank_copy(source, 2:5, array_type)

        tiled = f._packed_spatial_allocate(Float32, 33, 2, array_type)
        try
            source = array_type(fixture.x)
            f._packed_spatial_encode_tile!(tiled, @view(source[1:32, :]), 1)
            f._packed_spatial_encode_tile!(tiled, @view(source[33:33, :]), 33)
            @test Array(tiled.payload) == fixture.payload
            @test Array(tiled.scales) == fixture.scales
            @test_throws ArgumentError f._packed_spatial_encode_tile!(tiled, source[1:1, :], 2)
            @test_throws ArgumentError f._packed_spatial_encode_tile!(tiled, source[1:5, :], 1)
            @test_throws DimensionMismatch f._packed_spatial_encode_tile!(tiled, source[:, 1:1], 1)
        finally
            f._packed_spatial_release!(tiled)
        end

        # Assembly copies each mode lane and each scale block without decoding.
        assembled = f._packed_spatial_allocate(Float32, 33, 2, Array)
        for (first, last) in ((1, 32), (33, 33))
            tile = f._packed_spatial_pack(array_type(fixture.x[first:last, :]))
            try
                f._packed_spatial_copy_tile!(assembled, tile, first)
            finally
                f._packed_spatial_release!(tile)
            end
        end
        @test assembled.payload == fixture.payload
        @test assembled.scales == fixture.scales

        if array_type === CuArray
            uploaded = f._packed_spatial_rank_copy(host_copy, [2, 1], CuArray)
            try
                @test Array(f._packed_spatial_block(uploaded, 1:33)) == decoded[:, [2, 1]]
                f._packed_spatial_copy_tile!(uploaded, host_copy, 1)
                @test Array(uploaded.payload) == fixture.payload
                @test Array(uploaded.scales) == fixture.scales
            finally
                f._packed_spatial_release!(uploaded)
            end
            # Separate CUDA handles share resident storage; closing the borrow
            # must leave the parent's packed allocations live.
            borrowed = f._packed_spatial_borrow(packed)
            @test borrowed.payload !== packed.payload
            @test pointer(borrowed.payload) == pointer(packed.payload)
            f._packed_spatial_release!(borrowed)
            @test Array(f._packed_spatial_block(packed, rows)) == decoded[rows, :]
            separate = f._packed_spatial_to_backend(packed, CuArray)
            try
                @test pointer(separate.payload) != pointer(packed.payload)
                @test Array(separate.payload) == fixture.payload
            finally
                f._packed_spatial_release!(separate)
            end
        end
    finally
        f._packed_spatial_release!(packed)
    end
end

function test_packed_spatial_projection(array_type)
    f = HighOrderMRI
    t = collect(range(-0.4, 0.6; length=11))
    v = collect(range(-0.7, 1.0; length=97))
    Acal = hcat(t, sin.(2.1 .* t))
    P = hcat(v, v .^ 2)
    co = ComplexF64[complex(sin(i+j), cos(2i-j)) / 11 for i in 1:11, j in 1:3]
    exact = ComplexF32.(cis.(-2π .* (P * transpose(Acal))) * co)
    backend_P, backend_A, backend_co = array_type(P), array_type(Acal), array_type(co)
    outputs = map((31, 64, 97)) do chunk_size
        f._dual_region_packed_spatial(backend_P, backend_A, backend_co;
            chunk_size, memory_budget_bytes=2^20)
    end
    for output in outputs
        @test output.S isa f.PackedSpatialBasis
        @test output.diagnostics.storage === :packed24
        @test output.diagnostics.bytes == 6*97*3+4*cld(97, 32)*3
        @test output.diagnostics.tile_rows % 32 == 0
        @test norm(f._packed_spatial_block(output.S, 1:97)-exact) / norm(exact) < 3e-7
        @test output.spatial_block([97, 2, 32, 33, 97]) == f._packed_spatial_block(output.S, [97, 2, 32, 33, 97])
    end
    @test outputs[1].S.payload == outputs[2].S.payload == outputs[3].S.payload
    required = 6*97*3+4*cld(97, 32)*3
    @test_throws ArgumentError f._dual_region_packed_spatial(backend_P, backend_A, backend_co;
        chunk_size=64, memory_budget_bytes=required-1)
    @test_throws ArgumentError f._dual_region_packed_spatial(backend_P, backend_A, backend_co;
        chunk_size=64, memory_budget_bytes=required+1)

    workspace = f.projection_workspace(backend_P, Acal, co, 32)
    try
        # Host input tiles with GPU buffers are the parallel deployment boundary.
        projected = f.project_tile!(workspace, P[1:32, :])
        @test Array(projected) ≈ exact[1:32, :] rtol=2e-6 atol=2e-7
        tail = f.project_tile!(workspace, P[97:97, :])
        @test size(tail) == (1, 3)
        @test Array(tail) ≈ exact[97:97, :] rtol=2e-6 atol=2e-7
    finally
        f.release_projection_workspace!(workspace)
    end
end

@testset "Uniform packed spatial basis" begin
    @testset "CPU" begin
        test_packed_spatial_storage(Array)
        test_packed_spatial_projection(Array)
    end
    @test_throws ArgumentError HighOrderMRI._packed_spatial_pack(reshape(ComplexF32[NaN], 1, 1))
    if CUDA.functional()
        @testset "CUDA" begin
            test_packed_spatial_storage(CuArray)
            test_packed_spatial_projection(CuArray)
        end
    end
end
