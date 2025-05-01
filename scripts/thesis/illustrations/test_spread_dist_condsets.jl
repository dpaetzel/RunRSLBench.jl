using Distributions
using Random
using RSLModels.Utils
using RSLModels.Intervals

using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

using RunRSLBench.Experiments
using RunRSLBench.Plots

function doit()
    ncondsets = 5
    idxs = gridindices(ncondsets)
    fig = Figure(; size=(200 * 3, 200 * 2))
    K = 10
    condsets = []
    rng = Random.Xoshiro(111)
    means_beta = []
    rates_var_beta = []
    spreads_min = []
    while length(condsets) < length(idxs)
        mean_beta = Float32(rand(rng, Uniform(0.01f0, 0.99f0)))
        rate_var_beta = Float32(rand(rng, Uniform(0.0f0, 1.0f0)))
        spread_min = Float32(rand(rng, Uniform(0.0f0, 0.5f0)))

        # Choose one!
        dist =
            fit_moments(Beta, mean_beta, varfromrate(mean_beta, rate_var_beta))
        # dist = Beta(1.0f0, 1.0f0)
        # dist = Beta(Float32(rand(rng) * 100000), Float32(rand(rng) * 100000))

        condset, _ = Intervals.draw_intervals(
            rng,
            2;
            rate_coverage_min=0.8f0,
            params_spread=(; a=dist.α, b=dist.β),
        )
        if length(condset) == K
            push!(condsets, condset)
            push!(means_beta, mean_beta)
            push!(rates_var_beta, rate_var_beta)
            push!(spreads_min, spread_min)
        end
    end

    set_mytheme!()
    for (idx_condset, idx) in enumerate(idxs)
        title = LaTeXString(join(string.(round.([
            means_beta[idx_condset],
            rates_var_beta[idx_condset],
            spreads_min[idx_condset],
        ], digits=2)), ", "))
        # println(title)
        ax = Axis(
            fig[idx...];
            limits=((-0.05, 1.05), (-0.05, 1.05)),
            xticks=[0, 1],
            yticks=[0, 1],
            # title,
        )
        for cond in condsets[idx_condset]
            poly!(ax, cond; args_poly_condset...)
        end
    end

    display(fig)
    println()

    safesave(
        plotsdir(
            "illustrations",
            "Benchmarks",
            "Method",
            savename("ExampleCondsets", (;), "pdf"),
        ),
        fig,
    )

    return nothing
end
