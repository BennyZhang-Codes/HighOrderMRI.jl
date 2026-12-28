# Independent FP64 polynomials and scalar summation keep the reference separate
# from the production basis and phase helpers.
function explicit_reference_basis(x, y, z)
    r2 = x*x + y*y + z*z
    return (
        1.0, x, y, z, x*y, z*y, 3z*z - r2, x*z, x*x - y*y,
        3y*x*x - y*y*y, x*y*z, (5z*z - r2)*y, 5z*z*z - 3z*r2,
        (5z*z - r2)*x, (x*x - y*y)*z, x*x*x - 3x*y*y,
    )
end

function explicit_reference_matrix(grid, kspha, times, fieldmap, csm, mask)
    ns = length(times)
    nc = size(csm, ndims(csm))
    indices = findall(vec(mask))
    matrix = zeros(ComplexF64, ns * nc, length(mask))
    sensitivities = reshape(csm, :, nc)
    for v in indices
        basis = explicit_reference_basis(Float64(grid.x[v]), Float64(grid.y[v]), Float64(grid.z[v]))
        for s in 1:ns
            ϕ = Float64(times[s]) * Float64(fieldmap[v])
            for q in axes(kspha, 1)
                ϕ += Float64(kspha[q, s]) * basis[q]
            end
            P = cis(2π * ϕ) / sqrt(length(indices))
            for c in 1:nc
                matrix[s + (c - 1) * ns, v] = P * ComplexF64(sensitivities[v, c])
            end
        end
    end
    return matrix
end
