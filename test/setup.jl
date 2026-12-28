using Test
using HighOrderMRI
using AbstractNFFTs
using CUDA
using LinearAlgebra
using LinearOperatorCollection
using LinearOperators
using NFFT
using Random
using Random: Xoshiro
using Serialization
using Statistics
import Libdl

# NonuniformFFTs activates itself on import, including for CPU arrays.
# Load it once and keep the small CPU fixtures on NFFT. CUDA tests switch
# backends locally and restore the previous backend in a finally block.
const TEST_CUDA_NFFT = CUDA.functional() && !isnothing(Base.find_package("NonuniformFFTs"))
if TEST_CUDA_NFFT
    import NonuniformFFTs
end
AbstractNFFTs.set_active_backend!(NFFT.backend())

# Device numbers are relative to CUDA_VISIBLE_DEVICES.
test_gpus(default="0,1") = parse.(Int, split(get(ENV, "HIGHORDERMRI_TEST_GPUS", default), ','))
test_enabled(name) = get(ENV, "HIGHORDERMRI_TEST_$name", "false") == "true"

const T = Float32


function highorder_lowrank_test_data(; nDyn::Int=2, nX::Int=4, nY::Int=4)
    nZ = 1
    nSam, nCha, nTerm = 12, 2, 9
    recon_terms = "111"

    grid = Grid(nX, nY, nZ, one(T), one(T), one(T))
    kspha = zeros(T, nTerm, nSam, nDyn)
    times = zeros(T, nSam, nDyn)

    for dyn = 1:nDyn
        times[:, dyn] .= range(zero(T), T(1e-3); length=nSam)
        kspha[2, :, dyn] .= range(T(-0.2), T(0.2); length=nSam)
        kspha[3, :, dyn] .= T(0.05 * (dyn - 1))
        kspha[5, :, dyn] .= T(1e-3 * dyn)
    end

    fieldmap = reshape(T.(0:(nX * nY - 1)) ./ T(nX * nY), nX, nY)
    csm = ones(Complex{T}, nX, nY, nCha)
    mask = trues(nX, nY)
    mask[1, 1] = false

    return grid, kspha, times, fieldmap, csm, mask, recon_terms
end


function rsvd_test_problem()
    grid, kspha, times, fieldmap, _, mask, _ = highorder_lowrank_test_data()
    nVox = sum(mask)
    nSam = size(kspha, 2)
    L_rank = 3
    p_oversample = 3
    L_total = L_rank + p_oversample

    fieldmap_masked = vec(fieldmap)[vec(mask)]
    bf = HighOrderMRI.basisfunc_spha(
        grid.x[vec(mask)],
        grid.y[vec(mask)],
        grid.z[vec(mask)],
        collect(1:size(kspha, 1)),
    )
    bf_err = bf[:, 5:end]
    kspha_err = kspha[5:end, :, 1]
    phase_ref =
        reshape(times[:, 1], :, 1) * reshape(fieldmap_masked, 1, :) +
        transpose(kspha_err) * transpose(bf_err)
    E_ref = @. cis(T(2π) * phase_ref)

    return (;
        grid,
        kspha,
        times,
        mask,
        nVox,
        nSam,
        L_rank,
        p_oversample,
        L_total,
        fieldmap_masked,
        bf_err,
        kspha_err,
        E_ref,
    )
end

function joint_operator_test_problem(nZ; nCha=2)
    T = Float32
    nX, nY, nSam, nDyn = 8, 9, 19, 3
    grid = Grid(nX, nY, nZ, T(0.8), T(1.3), T(0.9))
    kspha = zeros(T, 9, nSam, nDyn)
    times = repeat(reshape(collect(range(0f0, 1f-3; length=nSam)), :, 1), 1, nDyn)
    for d in 1:nDyn
        kspha[1, :, d] .= T(0.01d)
        kspha[2, :, d] .= range(-0.04f0, 0.05f0; length=nSam)
        kspha[3, :, d] .= range(0.03f0, -0.02f0; length=nSam)
        kspha[4, :, d] .= T(0.02d)
        kspha[5, :, d] .= range(-5f-4, 5f-4; length=nSam)
        kspha[9, :, d] .= T(2e-4d)
    end
    rng = Random.Xoshiro(827)
    fieldmap = randn(rng, T, nX, nY, nZ) .* T(5)
    csm = randn(rng, Complex{T}, nX, nY, nZ, nCha)
    mask = trues(nX, nY, nZ)
    mask[1, 1, 1] = mask[end, end, end] = false
    x = randn(rng, Complex{T}, length(mask))

    masked = vec(mask)
    bf = HighOrderMRI.basisfunc_spha(grid.x[masked], grid.y[masked], grid.z[masked], collect(1:9))
    temporal = permutedims(reshape(Float64.(kspha), 9, :))
    phase = temporal * Float64.(bf)' + vec(Float64.(times)) * vec(Float64.(fieldmap))[masked]'
    encoding = cis.(2π .* phase) ./ sqrt(count(mask))
    sensitivities = reshape(csm, :, nCha)[masked, :]
    exact = vcat([encoding .* transpose(sensitivities[:, c]) for c in 1:nCha]...)
    return (; grid, kspha, times, fieldmap, csm, mask, x, exact)
end


function per_readout_test_problem(; nZ::Int=1, nDyn::Int=3)
    nX, nY, nSam, nCha = 12, 13, 6, 2
    grid = Grid(nX, nY, nZ, T(0.8), T(1.3), T(1.1))
    spatial_size = nZ == 1 ? (nX, nY) : (nX, nY, nZ)
    nPixel = prod(spatial_size)
    kspha = zeros(T, 9, nSam, nDyn)
    times = zeros(T, nSam, nDyn)
    for dyn in 1:nDyn
        times[:, dyn] .= range(zero(T), T(1.2e-3 * dyn); length=nSam)
        kspha[1, :, dyn] .= T(0.01 * dyn)
        kspha[2, :, dyn] .= range(T(-0.04), T(0.05); length=nSam)
        kspha[3, :, dyn] .= range(T(0.03), T(-0.02); length=nSam) .* T(dyn)
        kspha[4, :, dyn] .= range(T(-0.02), T(0.025); length=nSam)
        kspha[5, :, dyn] .= range(T(-5e-4 * dyn), T(5e-4 * dyn); length=nSam)
        kspha[6, :, dyn] .= T(2e-4 * dyn)
        kspha[9, :, dyn] .= T(2e-4 * dyn)
    end
    coordinate = reshape(collect(range(-one(T), one(T); length=nPixel)), spatial_size)
    fieldmap = T(20) .* coordinate
    csm = Array{Complex{T}}(undef, spatial_size..., nCha)
    for cha in 1:nCha
        selectdim(csm, ndims(csm), cha) .=
            (one(T) .+ T(0.03 * cha) .* coordinate) .* cis.(T(0.05 * cha) .* coordinate)
    end
    mask = trues(spatial_size)
    mask[1] = mask[end] = false
    x = complex.(T(0.55) .+ T(0.45) .* vec(coordinate), T(0.2) .* vec(coordinate))
    return (; grid, kspha, times, fieldmap, csm, mask, x)
end


function per_readout_dense_encoding(data)
    nSam, nDyn = size(data.times)
    nCha = size(data.csm, ndims(data.csm))
    mask = vec(data.mask)
    nVox = count(mask)
    bf = HighOrderMRI.basisfunc_spha(
        data.grid.x[mask], data.grid.y[mask], data.grid.z[mask], collect(1:9),
    )
    fieldmap = vec(data.fieldmap)[mask]
    csm = reshape(data.csm, :, nCha)[mask, :]
    encoding = zeros(Complex{T}, nSam * nDyn * nCha, length(mask))
    for cha in 1:nCha, dyn in 1:nDyn
        phase = bf * data.kspha[:, :, dyn] .+ fieldmap * transpose(data.times[:, dyn])
        offset = (cha - 1) * nSam * nDyn + (dyn - 1) * nSam
        rows = (offset + 1):(offset + nSam)
        encoding[rows, mask] .= transpose(cis.(T(2π) .* phase)) .*
                                transpose(csm[:, cha]) ./ sqrt(T(nVox))
    end
    return encoding
end


per_readout_relative_error(actual, expected) =
    norm(actual - expected) / max(norm(expected), eps(T))
