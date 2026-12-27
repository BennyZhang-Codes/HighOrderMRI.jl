# julia --project=. demo/WeightedCUR2D.jl Spiral cpu
# julia --project=. demo/WeightedCUR2D.jl EPI cpu
# julia --project=. -t 8 demo/WeightedCUR2D.jl Spiral 0,1

demo_sequence = get(ARGS, 1, "Spiral")
demo_sequence in ("Spiral", "EPI") || error("Choose Spiral or EPI")
include("DemoCommon.jl")
import AbstractNFFTs

function reconstruct_weighted_cur(device)
    use_cuda = device != "cpu"
    gpus = use_cuda ? parse.(Int, split(device, ',')) : [0]
    use_cuda && CUDA.device!(first(gpus))
    storage = use_cuda ? CuArray : Array

    # Undo the scanner's zeroth-order correction, then apply the measured
    # zeroth-order phase once. The operator handles orders one to three.
    signal = ComplexF32.(data["kdata"])
    signal ./= exp.(ComplexF32(0, Float32(2π)) .* Float32.(k0_ecc))'
    signal .*= exp.(ComplexF32(0, Float32(-2π)) .* Float32.(ksphaMeasured[:, 1]))

    # The bundled EPI reached 0.75% on the development samples at rank 33.
    # Both examples still have to pass the independent 1% phase check.
    fixed_rank = demo_sequence == "EPI" ? 33 : nothing
    report = Ref{Any}()
    op = try
        HighOrderLowRankOp(gridding, Float32.(ksphaMeasured'), Float32.(datatime);
            recon_terms="0111", fieldmap=Float32.(b0), csm=ComplexF32.(csm), mask=Bool.(mask),
            method=:direct_shared, strategy=:global, policy=:weighted_cur,
            epsilon_H=0.01, rsvd_seed=1234, adaptive_options=(; fixed_rank),
            joint_basis_report=report,
            arrayType=storage, gpus, normal_distribution=length(gpus) > 1 ? :channel : :single)
    catch
        if isassigned(report) && hasproperty(report[], :mask_error)
            r = report[]
            @warn "W-CUR construction stopped before CG" r.failure_reason r.rank r.mask_error r.roi_error
        end
        rethrow()
    end
    try
        @info "W-CUR sampled phase errors" report[].rank report[].mask_error report[].roi_error
        image = recon_HOOp(op, storage(signal), storage(ComplexF32.(weightMeasured)), recParams)
        return image, report[]
    finally
        close(op)
    end
end

# Some measured EPI nodes lie outside NFFT.jl's CPU input range.
# Switch after computing the density weights so both examples keep the
# original weights and measured trajectory.
previous_backend = AbstractNFFTs.active_backend()
if demo_sequence == "EPI"
    import NonuniformFFTs
    AbstractNFFTs.set_active_backend!(NonuniformFFTs.backend())
end
image, audit = try
    reconstruct_weighted_cur(get(ARGS, 2, "cpu"))
finally
    AbstractNFFTs.set_active_backend!(previous_backend)
end
output = joinpath(mkpath("results"), splitext(data_mat)[1] * "_WCUR")
matwrite(output * ".mat", Dict("image" => image, "rank" => audit.rank,
    "mask_error" => audit.mask_error, "roi_error" => audit.roi_error))
fig = plt_image(abs.(rotl90(image)); title="$demo_sequence W-CUR", vmaxp=99.9, width=8)
fig.savefig(output * ".png", dpi=300, bbox_inches="tight", pad_inches=0)
@info "Saved complex image and magnitude preview" output
