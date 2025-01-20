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

function doit(K=10; seedstart=0)
    nseeds = 12
    fig = Figure(; size=(200 * 3, 200 * 4))
    idxs = gridindices(nseeds)
    condsets = Vector{Interval}[]
    seedoffset = -1
    while length(condsets) < nseeds
        seedoffset += 1
        rng = Random.Xoshiro(seedstart + seedoffset)
        epsilon = 0.1f0
        mean_beta = Float32(rand(rng, Uniform(epsilon, 1 - epsilon)))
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

        if length(condset) == K
            @info "Found another one, am at $(length(condsets))/$(nseeds)"
            push!(condsets, condset)
        end
    end

    ors = round.(overlap_rate.(condsets); digits=3)
    perm = sortperm(ors)
    condsets = condsets[perm]

    for (seedoffset, idx) in enumerate(idxs)
        condset = condsets[seedoffset]
        or = round(overlap_rate(condset); digits=3)
        ax = Axis(
            fig[idx...];
            title="K=$(length(condset)), OR=$or",
            xticks=[0.0, 1.0],
            yticks=[0.0, 1.0],
        )
        println()
        for cond in condset
            println(cond)
            println(Intervals.volume(cond))
            poly!(ax, cond; args_poly_condset...)
        end
    end

    display(fig)
    println()

    return nothing
end
