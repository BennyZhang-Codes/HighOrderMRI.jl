using HighOrderMRI, CUDA, LinearAlgebra, Random, LinearOperatorCollection

function weighted_cur_example(mode, gpus; roi_weight=0.25)
    mode in ("cpu", "single", "channel", "rank") ||
        throw(ArgumentError("Choose cpu, single, channel, or rank"))
    mode == "cpu" || CUDA.device!(first(gpus))
    array_type = mode == "cpu" ? Array : CuArray
    distribution = mode == "cpu" ? :single : Symbol(mode)

    nX, nY, nZ = 8, 9, 5
    nSam, nDyn, nCha = 31, 4, 6
    grid = Grid(nX, nY, nZ, 0.8f0, 1.1f0, 0.9f0)
    times = repeat(reshape(collect(range(0f0, 1f-3; length=nSam)), :, 1), 1, nDyn)
    kspha = zeros(Float32, 9, nSam, nDyn)
    for d in 1:nDyn
        kspha[1, :, d] .= 0.01f0d
        kspha[2, :, d] .= range(-0.04f0, 0.05f0; length=nSam)
        kspha[3, :, d] .= range(0.03f0, -0.02f0; length=nSam)
        kspha[4, :, d] .= 0.012f0d
        kspha[5, :, d] .= range(-0.003f0, 0.003f0; length=nSam)
        kspha[9, :, d] .= 0.002f0d
    end
    rng = Xoshiro(121)
    fieldmap = 6f0 .* randn(rng, Float32, nX, nY, nZ)
    csm = randn(rng, ComplexF32, nX, nY, nZ, nCha)
    mask = trues(nX, nY, nZ)
    mask[1] = mask[end] = false
    image = array_type(randn(rng, ComplexF32, length(mask)))

    configurations = (("adaptive dense", nothing, :dense), ("fixed Packed24", 5, :packed24))
    return map(configurations) do (name, fixed_rank, spatial_storage)
        report = Ref{Any}()
        op = HighOrderLowRankOp(grid, kspha, times; fieldmap, csm, mask,
            method=:direct_shared, strategy=:global, policy=:weighted_cur,
            epsilon_H=0.01, shared_rank_max=8, joint_basis_report=report,
            arrayType=array_type, gpus, normal_distribution=distribution,
            adaptive_options=(; time_samples=48, space_samples=56, fixed_rank,
                spatial_storage, roi_fraction=0.2, roi_weight))
        try
            predicted = op * image
            weights = array_type(repeat(range(0.5f0, 1f0; length=nSam*nDyn), nCha))
            normal = normalOperator(op, weights)
            output = similar(image)
            mul!(output, normal, image)
            @assert isfinite(norm(output))
            @assert report[].independent_audit_pass
            println(name, "  rank=", report[].rank, "  mask=", report[].mask_error,
                "  ROI=", report[].roi_error, "  predicted norm=", norm(predicted))
            return report[]
        finally
            close(op)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode = get(ARGS, 1, "cpu")
    gpus = parse.(Int, split(get(ARGS, 2, "0"), ','))
    roi_weight = parse(Float64, get(ARGS, 3, "0.25"))
    weighted_cur_example(mode, gpus; roi_weight)
end
