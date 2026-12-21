using LinearAlgebra
using Random
using Test

@testset "Weighted CUR cross and rounded weighted F0" begin
    MRI = HighOrderMRI
    rng = Random.Xoshiro(243)
    A = randn(rng, Float32, 21, 4) .* 0.2f0
    P = randn(rng, Float32, 65, 4) .* 0.4f0
    t = [1, 3, 4, 8, 10, 11, 16, 17, 21]
    j = [2, 6, 10, 18, 30, 43, 49]
    r = 4
    wt = [0.01, 0.03, 0.25, 0.04, 0.06, 0.19, 0.17, 0.12, 0.13]
    wv = [0.08, 0.18, 0.07, 0.16, 0.50, 0.12, 0.14]
    H = cispi.(2 .* (Float64.(A) * transpose(Float64.(P))))
    for h in (H,
        cispi.(2 .* (Float64.(A[:,1:1]) * transpose(Float64.(P[:,1:1])))),
        ones(ComplexF64, size(H)))
        x = h[t,j]
        weighted = Diagonal(sqrt.(wt)) * x * Diagonal(sqrt.(wv))
        cor = MRI._weighted_cur_cross_svd(x, wt, wv)
        ref = svd(weighted)
        rr = min(r, cor.resolved_rank)
        @test cor.factor.S ≈ ref.S
        @test cor.factor.U * Diagonal(cor.factor.S) * cor.factor.Vt ≈ weighted
        @test cor.resolved_rank == count(>(first(cor.factor.S)*1e-10), cor.factor.S)
        L = MRI._weighted_cur_time_map(cor, rr)
        @test Matrix(qr(L).Q)[:,1:rr] * Matrix(qr(L).Q)[:,1:rr]' ≈
            Matrix(qr(Diagonal(sqrt.(wv)) * ref.V[:,1:rr]).Q)[:,1:rr] *
            Matrix(qr(Diagonal(sqrt.(wv)) * ref.V[:,1:rr]).Q)[:,1:rr]'
        Q = ComplexF32.(h[:,j] * L)
        fit = MRI._weighted_cur_fit_map(Q[t,:], wt)
        Qw = Diagonal(sqrt.(wt)) * ComplexF64.(Q[t,:])
        co = adjoint(pinv(Qw; rtol=1e-10) * Diagonal(sqrt.(wt)))
        @test fit.info.numerical_rank == rr
        @test fit.map ≈ co rtol=1e-12
        S = h[t,:]' * fit.map
        @test Q * S' ≈ Q * (co' * h[t,:]) rtol=1e-12
        prediction = Q * ComplexF32.(S)'
        packed = MRI._packed_spatial_pack(ComplexF32.(S))
        probe = [2, 7, 31, 32, 33, 34, 48, 65]
        @test Q * MRI._packed_spatial_block(packed, probe)' ≈ prediction[:,probe] rtol=5e-7
        if rr > 1
            @test norm(Q * S' - Q * ((h[t,:]') * pinv(ComplexF64.(Q[t,:]))')') > 1e-3
            @test norm(Q * S' - Q * (transpose(h[t,:]) * fit.map)') > 0.1
        end
    end

    Z = zeros(ComplexF64, 4, 3)
    @test MRI._weighted_cur_cross_svd(Z, ones(4), ones(3)).resolved_rank == 0
    @test MRI._weighted_cur_fit_map(ComplexF32.(Z), ones(4)).map === nothing
    D = Matrix(Diagonal(ComplexF64[1, 2e-10im, 5e-11]))
    near = MRI._weighted_cur_cross_svd(D, ones(3), ones(3))
    @test near.resolved_rank == 2
    @test_throws ArgumentError MRI._weighted_cur_time_map(near, 0)
    @test_throws ArgumentError MRI._weighted_cur_time_map(near, 3)
    fit = MRI._weighted_cur_fit_map(ComplexF32.(D), ones(3))
    @test fit.map === nothing && fit.info.numerical_rank == 2
    @test MRI._weighted_cur_cross_svd(ones(ComplexF64, 3, 2), [0.0, 2.0, 1.0], [0.0, 1.0]).resolved_rank == 1
    @test_throws DimensionMismatch MRI._weighted_cur_cross_svd(D, [1,2], ones(3))
    @test_throws ArgumentError MRI._weighted_cur_cross_svd(D, [1,0,-1], ones(3))
    @test_throws ArgumentError MRI._weighted_cur_cross_svd(D, ones(3), zeros(3))
    D[3,2] = Inf
    @test_throws ArgumentError MRI._weighted_cur_cross_svd(D, ones(3), ones(3))
    @test_throws ArgumentError MRI._weighted_cur_fit_map(ComplexF32.(D), ones(3))
    @test_throws MethodError MRI._weighted_cur_fit_map(D, ones(3))
end
