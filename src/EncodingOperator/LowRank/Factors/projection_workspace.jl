"""Allocate owned FP64 projection buffers and a reusable rounded output tile."""
function projection_workspace(P, Acal, co, rows::Integer)
    rows > 0 || throw(ArgumentError("projection tile size must be positive"))
    size(P, 2) == size(Acal, 2) || throw(DimensionMismatch("projection feature dimensions"))
    size(Acal, 1) == size(co, 1) || throw(DimensionMismatch("projection calibration dimensions"))
    backend = _packed_spatial_is_cuda(P) ? CuArray : Array
    owned = backend === CuArray ? CuArray[] : nothing
    function remember(array)
        isnothing(owned) || push!(owned, array)
        return array
    end
    try
        calibration = remember(backend === CuArray ?
            (_packed_spatial_is_cuda(Acal) ? Float64.(Acal) : CuArray(convert(Matrix{Float64}, Acal))) : Float64.(Acal))
        coefficients = remember(backend === CuArray ?
            (_packed_spatial_is_cuda(co) ? ComplexF64.(co) : CuArray(convert(Matrix{ComplexF64}, co))) : ComplexF64.(co))
        return (; p=remember(backend{Float64}(undef, rows, size(P, 2))),
            θ=remember(backend{Float64}(undef, rows, size(Acal, 1))),
            h=remember(backend{ComplexF64}(undef, rows, size(Acal, 1))),
            z=remember(backend{ComplexF64}(undef, rows, size(co, 2))),
            tile=remember(backend{ComplexF32}(undef, rows, size(co, 2))),
            Acal=calibration, co=coefficients)
    catch
        isnothing(owned) || foreach(CUDA.unsafe_free!, owned)
        rethrow()
    end
end

function copy_projection_rows!(destination, source, rows, first_row=1)
    if first_row == 1 && rows == size(destination, 1) == size(source, 1)
        copyto!(destination, source)
    else
        for column in axes(destination, 2)
            destination_start = first_row+(column-1)*size(destination, 1)
            source_start = 1+(column-1)*size(source, 1)
            copyto!(destination, destination_start, source, source_start, rows)
        end
    end
    return nothing
end

"""
    project_tile!(workspace, Ptile; host_features=nothing)

Project `n` rows of `Ptile` in double precision and return a `ComplexF32`
view of `workspace.tile[1:n, :]`. The next call overwrites this view.

    θ = -2π .* (Ptile * transpose(Acal))    # [n, nCal]
    z = cis.(θ) * co                        # [n, rank]

For host input, `host_features` can hold the `Float64` rows before upload.
"""
function project_tile!(
    workspace,
    Ptile;
    host_features = nothing,
    )
    n = size(Ptile, 1)
    n <= size(workspace.p, 1) || throw(DimensionMismatch("projection tile exceeds workspace"))
    p, θ = @view(workspace.p[1:n, :]), @view(workspace.θ[1:n, :])
    h, z = @view(workspace.h[1:n, :]), @view(workspace.z[1:n, :])
    tile = @view workspace.tile[1:n, :]
    if workspace.p isa CuArray && !_packed_spatial_is_cuda(Ptile)
        if isnothing(host_features)
            copyto!(p, Float64.(Ptile))
        else
            @views host_features[1:n, :] .= Ptile
            copy_projection_rows!(workspace.p, host_features, n)
        end
        p .*= -1
    else
        p .= .-Float64.(Ptile)
    end
    mul!(θ, p, transpose(workspace.Acal))
    θ .*= 2π
    h .= complex.(cos.(θ), sin.(θ))
    mul!(z, h, workspace.co)
    tile .= z
    return tile
end

function release_projection_workspace!(workspace)
    # The workspace owns its device copies of Acal and co as well as the tiles.
    for array in values(workspace)
        array isa CuArray && CUDA.unsafe_free!(array)
    end
    return nothing
end
