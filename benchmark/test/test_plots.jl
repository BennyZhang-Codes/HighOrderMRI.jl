module CoilPlots2D
include(joinpath(@__DIR__, "..", "analysis", "plot_2d_coil_compression.jl"))
end

module CoilPlots3D
include(joinpath(@__DIR__, "..", "analysis", "plot_3d_coil_compression.jl"))
end

module ScalingPlots
include(joinpath(@__DIR__, "..", "analysis", "plot_2d_kernel_vs_lowrank_gpus.jl"))
end

@testset "GPU scaling labels and completed runs" begin
    mktempdir() do directory
        run = mkpath(joinpath(directory, "2d_kernel_lowrank_gpus_complete"))
        path = joinpath(run, "summary.csv")
        rows = [(; method, gpu_count, recon_mean_s=1.0, total_mean_s=2.0, recon_speedup_vs_baseline=1.0)
            for (gpu_count, methods) in enumerate((("HighOrderOp_Kernel", "HighOrderLowRankOp"),
                ("Explicit", "Incremental Shared"))) for method in methods]
        write_csv(path, rows)
        summary = ScalingPlots.read_csv_rows(path)
        for name in ("Explicit", "Incremental Shared")
            @test [r.gpu_count for r in ScalingPlots.method_rows(summary, name)] == [1, 2]
        end
        @test_throws ArgumentError ScalingPlots.newest_run_directory(directory)
        touch(joinpath(run, "comparison.csv"))
        @test ScalingPlots.newest_run_directory(directory) == run
    end
end

@testset "Coil summary CSV and offline figures" begin
    mktempdir() do directory
        path = joinpath(directory, "summary.csv")
        rows = [(status="ok", operator=operator, virtual_coils=coils,
            raw_complex_nrmse_mean=0.02, raw_complex_nrmse_std=0.001,
            magnitude_nrmse_mean=0.01, magnitude_nrmse_std=0.001,
            magnitude_ssim_mean=0.98, magnitude_ssim_std=0.001,
            setup_median_s=1.0, recon_median_s=4.0, operator_total_median_s=5.0,
            end_to_end_median_s=6.0, cg_speedup_vs_32=1.2,
            end_to_end_speedup_vs_32=1.1, retained_energy=0.99,
            note="quoted, metadata \"preserved\"")
            for operator in ("HighOrderKernelOp", "HighOrderLowRankOp") for coils in (4, 32)]
        write_csv(path, rows)
        restored = CoilPlots2D.finite_summary_rows(path)
        @test length(restored) == 4
        @test [r.operator for r in restored] == ["Explicit", "Explicit", "Incremental Shared", "Incremental Shared"]
        @test all(row -> row.note == "quoted, metadata \"preserved\"", restored)
        paths = CoilPlots2D.plot_2d_coil_compression!(directory)
        @test length(paths) == 2
        @test all(file -> isfile(file) && filesize(file) > 0, paths)
        svg = read(only(filter(file -> endswith(file, ".svg"), paths)), String)
        @test all(label -> occursin(label, svg), ("Fresh setup", "Explicit", "Incremental Shared"))
        write_csv(path, restored)
        @test CoilPlots2D.finite_summary_rows(path) == restored
        write_csv(path, [(status="ok", virtual_coils=4)])
        @test_throws ArgumentError CoilPlots2D.finite_summary_rows(path)
    end
    mktempdir() do directory
        path = joinpath(directory, "coil_compression_comparison.csv")
        rows = [(status="ok", virtual_coils=coils, magnitude_nrmse_mean=0.01,
            magnitude_nrmse_std=0.001, magnitude_ssim_mean=0.98, magnitude_ssim_std=0.001,
            total_median_s=4.0, total_std_s=0.01, retained_energy=0.99,
            note="quoted, metadata") for coils in (4, 32)]
        write_csv(path, rows)
        @test length(CoilPlots3D.finite_3d_coil_summary_rows(path)) == 2
        paths = CoilPlots3D.plot_3d_coil_compression!(directory)
        @test length(paths) == 2
        @test all(file -> isfile(file) && filesize(file) > 0, paths)
        @test occursin("Reused basis", read(only(filter(file -> endswith(file, ".svg"), paths)), String))
    end
end
