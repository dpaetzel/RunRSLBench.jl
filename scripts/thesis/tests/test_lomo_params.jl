using Distributions
using Random
using StatsBase
using CairoMakie
using KittyTerminalImages

using RSLModels.Intervals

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

    i1 = Interval([quantile(dist1, lquantile)], [quantile(dist1, uquantile)])
    i2 = Interval([quantile(dist2, lquantile)], [quantile(dist2, uquantile)])

    vol = Intervals.volume(intersection(i1, i2))
    push!(vols, vol)
end

println()
pvol0 = count(vols .== 0) / nsample
println(
    "p($hdi % highest density intervals of two random lomos overlaps) " *
    "= $pvol0",
)
