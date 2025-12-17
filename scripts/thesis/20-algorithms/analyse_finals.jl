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

function diagnostics(; reload=false)
    df = loadfinals(; reload)

    # "chains_mae_gitcommit=3684f3e07b0294f965df12c7078eae76e77dc6f9_nchains=4_nsample=2000_obsmodel=lognormal_randeffs=none_seed=4012497519168110872.jld2"
    # "chains_mae_gitcommit=3684f3e07b0294f965df12c7078eae76e77dc6f9_nchains=4_nsample=2000_obsmodel=gamma_randeffs=none_seed=4012497519168110872.jld2"
    fname = "chains_mae_gitcommit=3684f3e07b0294f965df12c7078eae76e77dc6f9_nchains=4_nsample=2000_obsmodel=gamma_randeffs=none_seed=4012497519168110872.jld2"
    chn = load_object("data/20-algorithms/sample_finals/$fname")

    params = MCMCChains.names(chn, :parameters)
    fig = _mytraceplot(chn, _sample_by_prefix(params, 2))
    CairoMakie.save("traceplot.pdf", fig)

    Main.@infiltrate
    error("Infiltrated")

    # Sneak peek.
    fig = plot_coef(chn, "β_K")
    CairoMakie.save("β_K.png", fig)
    fig = plot_coef(chn, "β_DX")
    CairoMakie.save("β_DX.png", fig)
    fig = plot_coef(chn, "β_rcm")
    CairoMakie.save("β_rcm.png", fig)

    layers =
        AOG.data(
            @chain df begin
                @by Cols(groupby_algvar..., ["params.dgp.DX", "params.dgp.K"]) begin
                    :μ = mean($"metrics.test.abserr.y_pred_dgp.mean.mean")
                end
            end
        ) *
        AOG.mapping(;
            layout="params.dgp.DX" => AOG.nonnumeric,
            # color="params.dgp.rate_coverage_min" => AOG.nonnumeric,
        ) *
        AOG.mapping("params.dgp.K", "μ") *
        (AOG.visual(Scatter) + AOG.linear())
    fig = AOG.draw(layers)
    display(fig)
    println()

    Main.@infiltrate
    error("Infiltrated")

    return nothing
end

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

function _mytraceplot(
    chn,
    params=names(chn, :parameters)[1:min(6, length(names(chn, :parameters)))],
)
    n = length(params)
    fig = Figure(; size=(800, 150n))
    for (i, p) in enumerate(params)
        ax = Axis(fig[i, 1]; ylabel=string(p))
        for c in 1:size(chn, 3)
            lines!(ax, chn[:, p, c].data; linewidth=0.5)
        end
    end
    return fig
end

"""
    _sample_by_prefix(syms::Vector{Symbol}, k::Int) -> Vector{Symbol}

Sample `k` random entries from each prefix group in `syms`.

Symbols are grouped by their prefix (the part before `[`), then `k` elements
are sampled without replacement from each group. Returns a flattened vector.

# Examples
```julia
syms = [Symbol("α[1]"), Symbol("α[2]"), Symbol("β[1]"), Symbol("β[2]")]
sample_by_prefix(syms, 1)  # e.g., [Symbol("α[2]"), Symbol("β[1]")]
```
"""
function _sample_by_prefix(syms::Vector{Symbol}, k::Int)
    # Group by prefix (everything before the "[").
    groups = Dict{String,Vector{Symbol}}()
    for s in syms
        prefix = split(String(s), "[")[1]
        push!(get!(groups, prefix, Symbol[]), s)
    end

    # Sample k from each group
    return vcat(
        [
            sample(g, min(k, length(g)); replace=false) for g in values(groups)
        ]...,
    )
end

function plot_coef(chn, prefix)
    params =
        filter(x -> startswith(string(x), prefix), names(chn, :parameters))
    fig = Figure(; size=(600, 400))
    ax = Axis(fig[1, 1]; xlabel="Coefficient", ylabel="Algorithm")
    for (i, p) in enumerate(params)
        samples = vec(chn[:, p, :].data)
        q = quantile(samples, [0.025, 0.5, 0.975])
        scatter!(ax, [q[2]], [i]; color=:black)
        rangebars!(ax, [i], [q[1]], [q[3]]; direction=:x)
    end
    ax.yticks = (1:length(params), string.(params))
    return fig
end

plot_coef(chn, "β_K")
plot_coef(chn, "β_DX")
plot_coef(chn, "β_rcm")
