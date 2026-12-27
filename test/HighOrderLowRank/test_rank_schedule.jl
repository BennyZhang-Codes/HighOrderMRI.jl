using Random

@testset "Rank and coil schedules" begin
    plan = HighOrderMRI.rank_shared_schedule
    schedules = (:balanced, :coil_rank, :coil_rank_compact)

    @testset "MID76 worker layouts" begin
        b = plan(31, 32, 5, :balanced)
        @test b.ranks == [1:6, 7:13, 14:19, 20:25, 26:31]
        @test b.parties == fill(collect(1:5), 32)
        @test b.local_ranks == repeat([1:6, 1:7, 1:6, 1:6, 1:6], 1, 32)

        c = plan(31, 32, 5, :coil_rank)
        @test c.ranks == [1:6, 7:19, 7:19, 19:31, 19:31]
        @test c.parties == repeat([[1, 2, 4], [1, 3, 5]], 16)
        @test c.local_ranks == repeat(hcat(
            [1:6, 1:13, 1:0, 2:13, 1:0],
            [1:6, 1:0, 1:13, 1:0, 2:13],
            [1:6, 1:12, 1:0, 1:13, 1:0],
            [1:6, 1:0, 1:12, 1:0, 1:13]), 1, 8)

        d = plan(31, 32, 5, :coil_rank_compact)
        @test d.ranks == [1:6, 7:13, 13:19, 19:25, 25:31]
        @test d.parties == b.parties
        @test d.local_ranks == repeat(hcat(
            [1:6, 1:7, 2:7, 2:7, 2:7],
            [1:6, 1:6, 1:7, 2:7, 2:7],
            [1:6, 1:6, 1:6, 1:7, 2:7],
            [1:6, 1:6, 1:6, 1:6, 1:7]), 1, 8)
        for p in (c, d)
            @test vec(sum(length, p.local_ranks[:, 1:4]; dims=2)) == [24, 25, 25, 25, 25]
        end
    end

    @testset "Exact coverage and tail coils" begin
        for (nrank, ncha) in ((1, 1), (4, 7), (7, 6), (19, 9)), nworker in 1:min(nrank, ncha),
            primary_worker in (nworker, nothing), schedule in schedules
            p = plan(nrank, ncha, nworker, schedule; primary_worker)
            @test size(p.local_ranks) == (nworker, ncha)
            @test length(p.ranks) == nworker
            @test length(p.parties) == ncha
            if primary_worker !== nothing
                @test p.ranks[primary_worker] == 1:(nrank ÷ nworker)
            end
            for c in 1:ncha
                @test sort(p.parties[c]) == findall(!isempty, p.local_ranks[:, c])
                @test vcat([p.ranks[i][p.local_ranks[i, c]] for i in p.parties[c]]...) == 1:nrank
            end
        end
        @test_throws ArgumentError plan(5, 4, 0, :balanced)
        @test_throws ArgumentError plan(4, 5, 5, :coil_rank)
        @test_throws ArgumentError plan(5, 4, 5, :coil_rank_compact)
        @test_throws ArgumentError plan(5, 4, 2, :balanced; primary_worker=3)
        @test_throws ArgumentError plan(5, 4, 2, :unknown)
    end

    @testset "Weighted normal with cross-rank terms" begin
        rng = MersenneTwister(76)
        q = randn(rng, ComplexF64, 8, 13)
        basis = randn(rng, ComplexF64, 6, 13)
        csm = randn(rng, ComplexF64, 6, 7)
        x = randn(rng, ComplexF64, 6)
        weights = rand(rng, 8)
        a = q * basis'
        reference = sum(conj.(csm) .* (a' * (weights .* (a * (csm .* x)))); dims=2)
        for schedule in schedules
            p = plan(13, 7, 5, schedule; primary_worker=3)
            y = zeros(ComplexF64, length(x))
            for c in axes(csm, 2)
                blocks = map(p.parties[c]) do i
                    cols = p.ranks[i][p.local_ranks[i, c]]
                    q[:, cols] * basis[:, cols]'
                end
                signal = sum(block * (csm[:, c] .* x) for block in blocks)
                y .+= conj.(csm[:, c]) .* sum(block' * (weights .* signal) for block in blocks)
            end
            @test y ≈ vec(reference)
        end
    end
end
