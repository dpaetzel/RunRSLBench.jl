using Distributions
using Random
using RSLModels.Utils
using RSLModels.Intervals

using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

using RunRSLBench.Plots

function doit()
    nseeds = 12
    fig = Figure(; size=(200 * 3, 200 * 4))
    idxs = gridindices(nseeds)
    for (seed, idx) in enumerate(idxs)
        rng = Random.Xoshiro(seed)
        mean_beta = Float32(rand(rng, Uniform(0.01f0, 0.99f0)))
        rate_var_beta = Float32(rand(rng, Uniform(0.0f0, 1.0f0)))
        spread_min = Float32(rand(rng, Uniform(0.0f0, 0.5f0)))

        # Choose one!
        dist =
            fit_moments(Beta, mean_beta, varfromrate(mean_beta, rate_var_beta))
        # dist = Beta(1.0f0, 1.0f0)
        # dist = Beta(Float32(rand(rng) * 100000), Float32(rand(rng) * 100000))

        _, condset = Intervals.draw_intervals(
            rng,
            2;
            params_spread=(; a=dist.α, b=dist.β),
        )

        ax = Axis(fig[idx...])
        for cond in condset
            poly!(ax, cond; args_poly_condset...)
        end
    end

    display(fig)
    println()

    return nothing
end
