using Test
using HighOrderMRI
using LinearAlgebra

include("test_HighOrderLowRank.jl")
include("test_dual_region_sampling.jl")
include("test_dual_region_fit.jl")
include("test_weighted_cur_sampling.jl")
include("test_weighted_cur_fit.jl")
include("test_dual_region_builder.jl")
include("test_packed_spatial_basis.jl")
include("test_packed_spatial_operator.jl")
include("test_dual_region_projection.jl")
include("test_HighOrderExplicit.jl")
include("test_Concomitant.jl")
include("test_explicit_gpu.jl")
include("test_explicit_multi_gpu.jl")
include("test_explicit_phase_cache.jl")
include("test_explicit_interface.jl")
include("test_operator_families.jl")
include("test_CoilCompression.jl")
include("test_ImageMetrics.jl")
include("test_ReconstructionStability.jl")
