# Tests

Run the suite from the repository root with Julia 1.12 or later.

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

For a CPU-only run, set `CUDA_VISIBLE_DEVICES=""` and leave the optional
GPU test flags unset. With CUDA available, the suite also runs device
tests. Some tests use all visible GPUs, so limit visibility before
starting Julia.

## Run a subset

`setup.jl` loads the test dependencies and defines the small synthetic
problems used across suites. After instantiating the project, run a group
or one file in a fresh Julia process.

```sh
julia --project=. -e 'include("test/setup.jl"); include("test/LowRank/runtests.jl")'
julia --project=. -e 'include("test/setup.jl"); include("test/LowRank/Basis/weighted_cur.jl")'
```

| Directory | Coverage |
| --- | --- |
| `Explicit/` | Array and CUDA implementations, phase reuse, multi-GPU setup and cleanup. Load `Explicit/reference.jl` before the resident, multi-GPU or interface tests. |
| `LowRank/Basis/` | Readout factors, spatial sharing, Direct Shared, Dual Region and Weighted CUR. |
| `LowRank/Factors/` | Dense and Packed24 storage, projection, transfer and regeneration. |
| `LowRank/Execution/` | Normal products, adjoints, streaming, GPU schedules and pruned FFTs. |
| `Recon/` | Coil compression, image metrics, density weights and CGNR. |

The two files at the root, `operator_families.jl` and `concomitant.jl`,
compare operators across families.

## Optional CUDA tests

Use a Julia environment that can load NonuniformFFTs 0.9.6 alongside the
local project. The numbers in `HIGHORDERMRI_TEST_GPUS` refer to visible
CUDA devices. For example, with two visible GPUs the following command
also exercises distributed normal products.

```sh
HIGHORDERMRI_TEST_GPUS=0,1 HIGHORDERMRI_TEST_MULTIGPU_NORMAL=true \
    julia --threads=auto --project=. test/runtests.jl
```

Set any of the following flags to `true` to include additional checks.

| Variable | Coverage |
| --- | --- |
| `HIGHORDERMRI_TEST_BATCHED_NORMAL` | Coil batches and gather kernels |
| `HIGHORDERMRI_TEST_PACKED_EXECUTION` | Packed24 projection and operator products |
| `HIGHORDERMRI_TEST_DUAL_REGION_EXTENSION` | Dual Region budget expansion |
| `HIGHORDERMRI_TEST_PRUNED_NORMAL` | Native kernels and Pruned VkFFT |

For pruned FFTs, build the [native resources](../deps/pruned_fft/README.md)
and set `HIGHORDERMRI_NATIVE_PTX` and `HIGHORDERMRI_VKFFT_LIBRARY`.
