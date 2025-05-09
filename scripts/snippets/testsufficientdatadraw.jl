using Accessors
using Distributions
using LandscapeSimple
using MGARegressors
using MLFlowUtils
using MLJ
using NearestNeighbors
using Random
using Serialization
using StatsBase

using AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

using RSLModels.Intervals
using RSLModels.Models
using RSLModels.ScoresLiterate
using RSLModels.Utils
using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.RuleSupport
using RunRSLBench.Utils

# TODO Deduplicate with compare_draw_summaries.jl
# TODO Consider to put this into Intervals
function getcondset(rng, DX, rate_coverage_min)
    # TODO I changed the `mean_beta` distribution here!
    mean_beta = Float32(rand(rng, Uniform(0.1f0, 0.9f0)))
    rate_var_beta = Float32(rand(rng, Uniform(0.0f0, 1.0f0)))
    spread_min = Float32(rand(rng, Uniform(0.0f0, 0.5f0)))

    vardist = varfromrate(mean_beta, rate_var_beta)
    dist = fit_moments(Beta, mean_beta, vardist)

    intervals, rate_coverage, M = draw_intervals(
        rng,
        DX;
        rate_coverage_min=rate_coverage_min,
        params_spread=(; a=dist.α, b=dist.β),
        spread_min=spread_min,
        usemmap=false,
        n_intervals_max=10,
    )
    return intervals
end

function show_Nfactors(DXs=[2, 5, 9, 14], Nfactors=[128, 256, 512])
    println("| DX | Nfactor | N |")
    println("|--|--|--|")
    for (DX, Nfactor) in Iterators.product(DXs, Nfactors)
        println("| $DX | $Nfactor | $(2^DX * Nfactor) |")
    end
end

function doit(DX, Nfactor_big=128; seed=1)
    rng = Random.Xoshiro(seed)

    Nbig = 2^DX * Nfactor_big
    @show Nbig
    m = ceil(Int, log2(Nbig))
    X = sobols(DX; m=m)

    fig = Figure()

    condsets = []
    Ns = Dict()
    cms = Dict()
    ncondsets = 5
    while length(condsets) < ncondsets
        condset = getcondset(rng, DX, 0.8f0)
        while !(4 <= length(condset) <= 20)
            condset = getcondset(rng, DX, 0.8f0)
        end
        push!(condsets, condset)

        for m_ in 1:m
            N = 2^m_
            M = elemof(X[:, begin:N], condset)
            push!(get!(cms, length(condsets), []), countmap(eachrow(M)))
            push!(get!(Ns, length(condsets), []), N)
        end

        ax = Axis(
            fig[1, length(condsets)];
            xticks=Ns[length(condsets)],
            title="K=$(count([!c.isdefault for c in condset]))",
        )
        scatter!(ax, Ns[length(condsets)], length.(cms[length(condsets)]))
    end
    Label(fig[0, :], "DX=$DX"; tellwidth=false)
    display(fig)
    println()

    condset = condsets[1]
    cms = cms[1]

    # Transform `Bool` patterns to `Int`s and plot pattern counts.
    fig = Figure()
    idxs = gridindices(div(m, 2); ncolumns=3)
    for (idx, m_) in zip(idxs, 1:2:m)
        cms_int =
            Dict(evalpoly(2, reverse(k)) => v for (k, v) in pairs(cms[m_]))
        local ax = Axis(fig[idx...]; title="Nfactor=$(2^m_ / 2^DX), N=$(2^m_)")
        barplot!(ax, collect(keys(cms_int)), collect(values(cms_int)))
    end
    Label(
        fig[0, :],
        "DX=$DX, K=$(count([!c.isdefault for c in condset]))";
        tellwidth=false,
    )
    display(fig)
    println()

    # Plot pattern counts ordered by count.
    fig = Figure()
    idxs = gridindices(div(m, 2); ncolumns=3)
    for (idx, m_) in zip(idxs, 1:2:m)
        counts = collect(values(cms[m_]))
        perm = sortperm(counts; rev=true)
        counts = counts[perm]
        local ax = Axis(fig[idx...]; title="Nfactor=$(2^m_ / 2^DX), N=$(2^m_)")
        barplot!(ax, 1:length(counts), counts)
    end
    Label(
        fig[0, :],
        "DX=$DX, K=$(count([!c.isdefault for c in condset]))";
        tellwidth=false,
    )
    display(fig)
    println()

    if false
        counts_final = collect(values(cms[end]))
        fig = Figure()
        ax = Axis(fig[1, 1]; yscale=log10)
        hist!(ax, counts_final; bins=30)
        Label(
            fig[0, :],
            "DX=$DX, K=$(count([!c.isdefault for c in condset]))";
            tellwidth=false,
        )
        display(fig)
        println()
    end

    return nothing
end

"""
Lower bound on the number of points in `d` dimensions such that (given
theoretical(!) optimal placement of the points) the largest axis-parallel
hyperrectangle that does not contain one of the points has volume at most `vol`.

From Aistleitner et al. 2017, On the size of the largest empty box amidst a
point set.
"""
function Ngt(vol, d)
    return ceil(Int, (4 * vol)^(-1) * (1 - 4 * vol) * log2(d))
end

function show_Ngt(vols=[0.01, 0.001, 0.0001], DXs=[2, 5, 9, 14])
    println("| DX | vol | N ≥ _ |")
    println("|--|--|--|")
    for (DX, vol) in Iterators.product(DXs, vols)
        println("| $DX | $vol | $(Ngt(vol, DX)) |")
    end
end

"""
Sobol' sequence of length `N = 2^t` and `t = 2^(k+1) - 1`. Only two-dimensional
domain considered.

From Rote and Tichy 1996, Quasi-Monte-Carlo methods and the dispersion of point
sequences.
"""
function disp_sobol_lbound_rote(k)
    t = 2^(k + 1) - 1
    @show t
    N = big(2)^t
    @show N
    lbound = 1 / (2^((t - 3) / 2)) - 1 / (2^(t - 3))
    @show lbound
    lbound_approx = 1 / sqrt(2 * N)
    @show lbound_approx
end
