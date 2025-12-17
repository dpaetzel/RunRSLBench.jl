using Dates
using Distributions
using JLD2
using LinearAlgebra
using Random
using Turing

using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings
using PlotUtils

using RunRSLBench.Experiments
using RunRSLBench.Utils

groupby_grid =
    ["params.dgp.DX", "params.dgp.K", "params.dgp.rate_coverage_min"]

groupby_dgp = [
    # Keep these.
    "params.dgp.DX",
    "params.dgp.K",
    "params.dgp.rate_coverage_min",
    "params.dgp.rate_coverage",
    "params.dgp.rate_overlap",
    # Group by these.
    "params.dgp.sha_condset",
    "params.dgp.seeddgp",
]

groupby_algvar = ["params.algorithm", "params.variant"]

groupby_run = [
    "params.run.idx_rep"
    "params.run.seedtrain"
]

function analyse(; reload=false)
    df = loadfinals(; reload)

    # Display total runtime.
    display(
        @chain df begin
            @rsubset string($"params.run.seedtrain") == "100"
            @rtransform $"d" = Dates.value($"duration")
            @combine $"Σ_seedtrain=100 duration" =
                Dates.canonicalize(Millisecond(div(sum($"d"), 45)))
        end
    )

    # Quick first viz.
    mapKDX = AOG.mapping(;
        row="params.dgp.K" => AOG.nonnumeric,
        col="params.dgp.DX" => AOG.nonnumeric,
    )
    layers =
        AOG.data(@rsubset df $"params.dgp.rate_coverage_min" == 0.8) *
        mapKDX *
        AOG.mapping(
            "params.variant",
            # "metrics.test.abserr.y.mean.mean",
            "metrics.test.abserr.y_pred_dgp.mean.mean",
        ) *
        AOG.visual(Scatter)
    fig = AOG.draw(layers)
    display(fig)
    println()

    # Show an overview for rough prior range calibration.
    overview(df, metric)

    Main.@infiltrate
    error("Infiltrated")

    return nothing
end

function overview(df, metric)
    println("Pooled statistics of $metric:")
    display(summarystats(df[:, metric]))
    println()

    display(@by df ["params.idx_algvar"] :metric_mean = mean($metric))
    println()

    println(
        "Mean SD per grid cell: ",
        mean(
            (@by df groupby_grid $"std_per_grid_cell" =
                std($metric)).std_per_grid_cell,
        ),
    )
    println()

    let incellcv =
            (@by df Cols(groupby_algvar, groupby_dgp) $"out" =
                std($metric) / mean($metric)).out
        println("Summary stats of CV of all DGP×Algvar combos")
        display(summarystats(incellcv))
    end

    return nothing
end
