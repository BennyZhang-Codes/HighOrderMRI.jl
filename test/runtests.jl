include("setup.jl")

include("LowRank/runtests.jl")

include("Explicit/reference.jl")
include("Explicit/array.jl")
include("Explicit/resident.jl")
include("Explicit/multi_gpu.jl")
include("Explicit/interface.jl")

include("operator_families.jl")
include("concomitant.jl")

include("Recon/coil_compression.jl")
include("Recon/image_metrics.jl")
include("Recon/reconstruction.jl")
include("test_voxel_aperture.jl")
