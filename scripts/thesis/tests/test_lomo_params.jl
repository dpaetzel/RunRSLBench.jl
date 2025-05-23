using Distributions
using Random
using StatsBase
using CairoMakie
using KittyTerminalImages
using StatsBase

using RSLModels.Intervals

function doold()
    rng = Random.Xoshiro(7)

    distmu = Uniform(0, 1)
    distsigma = Uniform(1 / 1000, std(distmu) / 2)

    # Define HDI.
    hdi = 80
    lquantile = (1 - hdi / 100) / 2
    uquantile = 1 - lquantile

    dists = []
    for _ in 1:20
        mu = rand(rng, distmu)
        sigma = rand(rng, distsigma)
        push!(dists, Distributions.Normal(mu, sigma))
    end

    # Plot examples.
    ax = Axis(Figure()[1, 1]; limits=(nothing, (0, 1)))
    for (idx, dist) in enumerate(dists)
        X = LinRange(quantile(dist, 0.01), quantile(dist, 0.99), 200)
        lines!(ax, pdf(dist, X), X)
    end
    display(current_figure())
    println()

    # Plot HDIs.
    ax = Axis(Figure()[1, 1])
    for (idx, dist) in enumerate(dists)
        lines!(
            ax,
            [idx, idx],
            [quantile(dist, lquantile), quantile(dist, uquantile)],
        )
    end
    display(current_figure())
    println()

    # Analyse the expected overlap of 80% HDIs.
    vols = []
    nsample = 1_000_000
    for _ in 1:nsample
        mu1 = rand(rng, distmu)
        sigma1 = rand(rng, distsigma)
        dist1 = Distributions.Normal(mu1, sigma1)

        mu2 = rand(rng, distmu)
        sigma2 = rand(rng, distsigma)
        dist2 = Distributions.Normal(mu2, sigma2)

        i1 = Interval(
            [quantile(dist1, lquantile)],
            [quantile(dist1, uquantile)],
        )
        i2 = Interval(
            [quantile(dist2, lquantile)],
            [quantile(dist2, uquantile)],
        )

        vol = Intervals.volume(intersection(i1, i2))
        push!(vols, vol)
    end

    println()
    pvol0 = count(vols .== 0) / nsample
    return println(
        "p($hdi % highest density intervals of two random lomos overlaps) " *
        "= $pvol0",
    )
end

function doit(seed=31)
    rng = Random.Xoshiro(seed)

    # Define HDI.
    hdi = 80
    lquantile = (1 - hdi / 100) / 2
    uquantile = 1 - lquantile

    for K in [1, 2, 4, 9, 20]
        fig = Figure(; size=(150 * 5, 150))
        for i in 1:5
            # 0.144 ≈ std(Uniform(0, 1)) / 2
            σmin = 1.0f-4
            c = 0.25
            σmax = c / sqrt(K + 1)
            σrange = (σmin, σmax)

            # Split range of means into (K+1)+1 strata (the first +1 due to the
            # default rule).
            bounds = LinRange(0, 1, K + 2)
            lbounds = bounds[1:(end - 1)]
            ubounds = bounds[2:end]
            μ = rand.(rng, Uniform.(lbounds, ubounds))
            σ = rand(rng, Uniform(σrange...), K + 1)

            lomos = Normal.(μ, σ)

            k = min(
                rand(rng, 1:(2 * ceil(Int, sqrt(length(lomos))))),
                length(lomos),
            )
            ax = Axis(
                fig[1, i];
                title="K=$K, k=$k",
                limits=((0, k + 1), (-0.1, 1.1)),
            )
            let lomos = sample(rng, lomos, k; replace=false)
                for (idx, lomo) in enumerate(lomos)
                    scatter!(ax, [idx], [mean(lomo)]; marker=:hline)
                    lines!(
                        ax,
                        [idx, idx],
                        [quantile(lomo, lquantile), quantile(lomo, uquantile)],
                    )
                end
            end
        end
        display(fig)
        println()
    end

    return nothing
end
