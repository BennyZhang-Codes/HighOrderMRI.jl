function test_dual_region_operator(array_type)
    d = joint_operator_test_problem(8)
    settings = (; method=:direct_shared, strategy=:global, policy=:dual_region,
        fieldmap=d.fieldmap, csm=d.csm, mask=d.mask, epsilon_H=0.01, arrayType=array_type, gpus=[0])
    report = Ref{Any}()
    op = HighOrderLowRankOp(d.grid, d.kspha, d.times; settings..., joint_basis_report=report)
    try
        @test report[].construction_status === :computed
        @test max(report[].mask_error, report[].roi_error) < settings.epsilon_H
        @test report[].rank == size(op.basis, 2)
        predicted = Array(op * array_type(d.x))
        reference = d.exact * d.x[vec(d.mask)]
        @test norm(predicted - reference) / norm(reference) < 0.01
        y = randn(Random.Xoshiro(55), ComplexF32, size(op, 1))
        @test dot(predicted, y) ≈ dot(d.x, Array(op' * array_type(y))) rtol=1e-4
    finally
        close(op)
    end
    @test_throws ErrorException HighOrderLowRankOp(d.grid, d.kspha, d.times; settings...,
        epsilon_H=1e-10, shared_rank_max=1, joint_basis_report=report)
    @test report[].construction_status !== :computed
    @test_throws ArgumentError HighOrderLowRankOp(d.grid, d.kspha, d.times;
        policy=:dual_region)
    @test_throws ArgumentError HighOrderLowRankOp(d.grid, d.kspha, d.times; settings...,
        adaptive_options=(; selection_pairs=32))
end

@testset "Direct Shared Global dual-region operator" begin
    test_dual_region_operator(Array)
    if CUDA.functional() && Base.find_package("NonuniformFFTs") !== nothing
        previous = AbstractNFFTs.active_backend()
        try
            @eval import NonuniformFFTs
            AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
            test_dual_region_operator(CuArray)
        finally
            AbstractNFFTs.set_active_backend!(previous)
        end
    end
end
