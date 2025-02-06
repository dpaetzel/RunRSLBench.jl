using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using DrWatson
using Distances
using KittyTerminalImages
using LaTeXStrings
using ProgressMeter
using Serialization

using Accessors
using DataFrames
using DataFramesMeta
using Distributions
using MLJ
using Random
using StatsBase

using RSLModels.Intervals
using RSLModels.Models
using RSLModels.ScoresLiterate
using RSLModels.Utils

using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.SklearnDT

using MGARegressors
const MGA = MGARegressors

function doit()
    DX = 2

    seed = 1
    rate_coverage_min = 0.8f0

    rate_std = 0.05f0
    p_rmadd = 0.1f0

    rngdata = Random.Xoshiro(seed + 1)
    rngwalk = Random.Xoshiro(seed + 2)

    N = 100
    nsteps = 30
    df = DataFrame()

    git = "1916e90dde807ffaf70291923f618ffca697c994-dirty"
    jobid = "657231"
    dfdgps, _ = Experiments.dgps(jobid; git=git)

    # Filter 2D DGPs with rcm=0.8.
    dfdgps = @subset dfdgps $"DX" .== 2 .&&
                   $"rate_coverage_min" .== 0.8f0 .&&
                   $"K" .== 2
    # dfdgp = @subset dfdgps $"rate_overlap" .== median($"rate_overlap")
    # if nrow(dfdgp) != 1
    #     error("median not unambiguous")
    # end

    fig = Figure(; size=(450, 600))
    idxs = gridindices(nrow(dfdgps); ncolumns=2)
    for (idx, row) in zip(idxs, eachrow(dfdgps))
        dgp = row.dgp

        # Generate data.
        N = 300
        X, y, _ = draw_data(rngdata, dgp, N)
        X_test, y_test, _ = draw_data(rngdata, dgp, 10 * N)

        # Get DGP Absolute Error distribution.
        ypred_test = output_mean(dgp, X_test)
        ae_test = abs.(y_test .- ypred_test)

        # Fit DT.
        config = DTRegressor(; ccp_alpha=0.01)
        mach = machine(config, MLJ.table(X'), y)
        fit!(mach; verbosity=0)
        ypred_test_dt = MLJ.predict(mach, MLJ.table(X_test'))
        ae_test_dt = abs.(y_test .- ypred_test_dt)

        worse_factor = 3
        p_notworsedgp = round(
            count(ae_test_dt .<= ae_test .* worse_factor) / length(ae_test_dt);
            sigdigits=2,
        )

        # Plot.
        g = GridLayout(fig[idx...]; alignmode=Outside(7))
        Box(fig[idx...]; cornerradius=10, color=:white)
        bins = LinRange(0, max(maximum(ae_test), maximum(ae_test_dt)), 30)
        ax = Axis(g[1, 1]; title="DGP")
        hist!(ax, ae_test; bins=bins)
        ax_dt = Axis(
            g[2, 1];
            title="DT p(≤ $worse_factor DGP errors)=$p_notworsedgp",
        )
        hist!(ax_dt, ae_test_dt; bins=bins)
        linkxaxes!(ax, ax_dt)
    end
    fig[0, :] = Label(fig, "Distribution of Absolute Errors")
    display(fig)
    return println()
end

"""
For the value `v` in `y1` at the given quantile `q`, compute what quantile of
`y2` that value `v` is at.

TODO Add probabilistic interpretation
"""
function quantile_quantile(y1, y2; q=0.5)
    v = quantile(y1, q)
    return quantilerank(y2, v)
end
