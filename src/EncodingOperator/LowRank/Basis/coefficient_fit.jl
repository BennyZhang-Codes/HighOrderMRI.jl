"""
    fit_temporal_coefficients(temporal, spatial, points, fit_map, chunk_size, arrayType)

Compute `Q = H[:, points] * fit_map'` in blocks of at most `chunk_size`
ADC rows. For `temporal[nPoint, d]` and `spatial[nVox, d]`, the `J` selected
voxels give a phase block with `J` columns. The `R × J` fit map yields
an `nPoint × R` temporal factor on the requested backend.
"""
function fit_temporal_coefficients(
    temporal :: Matrix{T},
    spatial  :: Matrix{T},
    points,
    fit_map,
    chunk_size,
    arrayType,
    ) where T <: AbstractFloat
    nPoint = size(temporal, 1)
    J, R = size(fit_map, 2), size(fit_map, 1)
    chunk_size = min(chunk_size, nPoint)
    a = b = transform = phase = encoding = q = nothing
    succeeded = false
    try
        a = arrayType(temporal)
        b = arrayType(spatial[points, :])
        transform = arrayType(Complex{T}.(fit_map'))
        phase = arrayType(zeros(T, chunk_size, J))
        encoding = arrayType(zeros(Complex{T}, chunk_size, J))
        q = arrayType(zeros(Complex{T}, nPoint, R))
        for first in 1:chunk_size:nPoint
            last = min(first + chunk_size - 1, nPoint)
            n = last - first + 1
            p = @view phase[1:n, :]
            e = @view encoding[1:n, :]
            mul!(p, @view(a[first:last, :]), transpose(b))
            @. e = cis(T(2π) * p)
            mul!(@view(q[first:last, :]), e, transform)
        end
        succeeded = true
        return q
    finally
        # Finish the last projection before freeing its inputs. The caller keeps q on success.
        joint_synchronize(arrayType)
        succeeded || joint_release!(q)
        for buffer in (a, b, transform, phase, encoding)
            joint_release!(buffer)
        end
    end
end

const joint_fit_coefficients = fit_temporal_coefficients
