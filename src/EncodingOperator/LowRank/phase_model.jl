"""
    lowrank_nfft_dims(shape)

Return the NFFT grid dimensions for `shape = (nX, nY, nZ)`.
A single slice uses a two-dimensional plan.
"""
lowrank_nfft_dims(shape) = shape[end] == 1 ? shape[1:2] : shape

"""
    lowrank_geometry(grid, nTerm)

Split the spherical harmonic terms between the NFFT and the residual
phase. The NFFT uses terms `2:4` in 3D. For a single slice it uses
`2:3` and leaves `kz*z` in the residual. Term 1 is the zeroth-order
phase applied to the temporal factor during setup.
"""
function lowrank_geometry(grid::Grid{T}, nTerm) where T
    nX, nY, nZ = grid.nX, grid.nY, grid.nZ
    MatrixSize = lowrank_nfft_dims((nX, nY, nZ))
    if nZ == 1
        nfft_term_range = 2:3
        residual_term_range = 4:nTerm
        voxel_spacing = T[grid.Δx, grid.Δy]
    else # kx, ky and kz are handled by the 3D NFFT.
        nfft_term_range = 2:4
        residual_term_range = 5:nTerm
        voxel_spacing = T[grid.Δx, grid.Δy, grid.Δz]
    end
    return (; nfft_term_range, residual_term_range, MatrixSize, voxel_spacing)
end

"""
    lowrank_nodes(kspha, terms, voxel_spacing)

Return NFFT nodes of size `(nDim, nSam, nDyn)` in cycles per voxel.
For axis `d` the node is `-k[d] * voxel_spacing[d]`. The sign converts
the positive physical phase to the negative exponent in AbstractNFFTs.
"""
function lowrank_nodes(
    kspha,
    terms,
    voxel_spacing :: AbstractVector{T},
    ) where T
    return -Array{T,3}(kspha[terms, :, :]) .* reshape(voxel_spacing, :, 1, 1)
end

"""
    lowrank_center_phase(nodes, shape)

Return the centre correction in cycles for each ADC sample, with samples
varying fastest within a readout. Each even grid axis contributes
`-nodes[d, :, :] / 2`. Odd axes need no correction.
"""
function lowrank_center_phase(nodes::AbstractArray{T}, shape) where T
    offsets = T[iseven(n) ? -0.5 : 0.0 for n in shape]
    return vec(sum(nodes .* reshape(offsets, :, 1, 1); dims=1))
end

"""
    lowrank_phase_matrices(times, fieldmap, bf, kspha_err)

Return Direct Shared features `A[nSam*nDyn, nErr+1]` and `P[nVox, nErr+1]`
for `H = cis.(2π .* (A * transpose(P)))`. The first column pairs ADC
time in seconds with static off-resonance in Hz. The remaining columns
pair dynamic coefficients with the corresponding spatial functions.
"""
function lowrank_phase_matrices(
    times :: AbstractMatrix{T},
    fieldmap,
    bf,
    kspha_err,
    ) where T
    spatial = hcat(Vector{T}(fieldmap), Matrix{T}(bf))
    temporal = hcat(vec(Matrix{T}(times)),
        permutedims(reshape(Array{T,3}(kspha_err), size(bf, 2), length(times))))
    return temporal, spatial
end

"""
    weighted_cur_phase_matrices(grid, kspha, times, fieldmap, mask_idx, terms)

Fill the residual features directly in masked voxel and readout order.
For spherical harmonics alone, each block needs only the columns in
`terms`. The first columns of `A` and `P` pair time with off-resonance.
"""
function weighted_cur_phase_matrices(
    grid :: Grid{T},
    kspha,
    times,
    fieldmap,
    mask_idx,
    terms,
    ) where T
    nPoint, nVox = length(times), length(mask_idx)
    P = Matrix{T}(undef, nVox, length(terms)+1)
    Threads.@threads :dynamic for first in 1:65536:nVox
        rows = first:min(first+65535, nVox)
        idx = @view mask_idx[rows]
        P[rows, 1] .= fieldmap[idx]
        P[rows, 2:end] .= basisfunc_spha(grid.x[idx], grid.y[idx], grid.z[idx], terms)
    end

    A = Matrix{T}(undef, nPoint, length(terms)+1)
    A[:, 1] .= vec(times)
    k = reshape(kspha, size(kspha, 1), :)
    Threads.@threads :dynamic for first in 1:16384:nPoint
        for i in first:min(first+16383, nPoint), (j, term) in enumerate(terms)
            A[i, j+1] = k[term, i]
        end
    end
    return A, P
end

"""
    incremental_phase_matrices(times, fieldmap, bf, coefficients)

Return the time and space matrices for sampled Incremental Shared.
They have the same sizes and phase convention as `lowrank_phase_matrices`.
Keep time and off-resonance in the last column to preserve the original
order of accumulation.
"""
function incremental_phase_matrices(
    times,
    fieldmap,
    bf,
    coefficients,
    )
    spatial = hcat(bf, fieldmap)
    temporal = hcat(permutedims(reshape(coefficients, size(bf, 2), :)), vec(times))
    return temporal, spatial
end

"""
    readout_offsets(offsets, nt=nothing)

Validate one-based ADC boundaries and return them as integers. Readout `d`
occupies `offsets[d]:(offsets[d+1]-1)`. When supplied, `nt` fixes the last
boundary at `nt + 1`.
"""
function readout_offsets(offsets, nt=nothing)
    offsets isa AbstractVector{<:Integer} ||
        throw(ArgumentError("Readout offsets must be an integer vector"))
    boundaries = Int.(collect(offsets))
    length(boundaries) >= 2 && first(boundaries) == 1 && all(>(0), diff(boundaries)) ||
        throw(ArgumentError("Supply one positive-length interval per readout, starting at one"))
    isnothing(nt) || last(boundaries) == nt + 1 ||
        throw(ArgumentError("Readout offsets must cover every ADC sample exactly"))
    return boundaries
end

const joint_phase_matrices = lowrank_phase_matrices
const _dual_region_offsets = readout_offsets
