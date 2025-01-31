using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using DrWatson
using KittyTerminalImages
using LaTeXStrings
using ProgressMeter
using Serialization

using Accessors
using DataFrames
using DataFramesMeta
using Distributions
using Random
using StatsBase

using RSLModels.Intervals
using RSLModels.Models
using RSLModels.ScoresLiterate
using RSLModels.Utils

using RunRSLBench.Experiments
using RunRSLBench.Plots

using MGARegressors
const MGA = MGARegressors

# TODO Deduplicate with compare_draw_summaries.jl
function DrWatson._wsave(filename, df::DataFrame, args...; kwargs...)
    return serialize(filename, df)
end

# TODO Deduplicate with compare_draw_summaries.jl
function getcondset(rng, DX, rate_coverage_min)
    # TODO I changed the `mean_beta` distribution here!
    mean_beta = Float32(rand(rng, Uniform(0.1f0, 0.9f0)))
    rate_var_beta = Float32(rand(rng, Uniform(0.0f0, 1.0f0)))
    spread_min = Float32(rand(rng, Uniform(0.0f0, 0.5f0)))

    vardist = varfromrate(mean_beta, rate_var_beta)
    dist = fit_moments(Beta, mean_beta, vardist)

    rate_coverage, intervals = draw_intervals(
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

function getcond(rng, X)
    # TODO I changed the `mean_beta` distribution here!
    mean_beta = Float32(rand(rng, Uniform(0.1f0, 0.9f0)))
    rate_var_beta = Float32(rand(rng, Uniform(0.0f0, 1.0f0)))
    spread_min = Float32(rand(rng, Uniform(0.0f0, 0.5f0)))

    vardist = varfromrate(mean_beta, rate_var_beta)
    dist = fit_moments(Beta, mean_beta, vardist)

    # Select a point to cover.
    idx = rand(rng, axes(X, 2))
    x = X[:, idx]

    interval = draw_interval(
        rng,
        x;
        params_spread=(; a=dist.α, b=dist.β),
        spread_min=spread_min,
    )
    return interval
end

function onestep(rng, condset, X; rate_std, p_rmadd, xmin, xmax)
    condsetnext = MGA.mutate_all_bounds(rng, condset, rate_std, xmin, xmax)

    if length(condsetnext) > 1 && rand(rng) < p_rmadd
        idx = rand(rng, eachindex(condsetnext))
        deleteat!(condsetnext, idx)
    end

    if rand(rng) < p_rmadd
        cond = getcond(rng, X)
        push!(condsetnext, cond)
    end

    return condsetnext
end

function doitonce2D()
    DX = 2

    seed = 1
    rate_coverage_min = 0.8f0

    rate_std = 0.05f0
    p_rmadd = 0.1f0

    rngmodel = Random.Xoshiro(seed)
    rngdata = Random.Xoshiro(seed + 1)
    rngwalk = Random.Xoshiro(seed + 2)

    N = 100
    nsteps = 30
    df = DataFrame()

    condset0 = getcondset(rngmodel, DX, rate_coverage_min)
    while length(condset0) != 2
        condset0 = getcondset(rngmodel, DX, rate_coverage_min)
    end
    dgp = draw_model(rngmodel, condset0)
    X, y, _ = draw_data_perrule(rngdata, dgp, N; defrulequota=0.33)
    K = length(condset0)

    condsets::Vector{Vector{Intervals.Interval{Float32}}} =
        [deepcopy(condset0)]
    dissims::Vector{Float32} = [0.0f0]

    condsetcurr = deepcopy(condset0)
    for step in 1:nsteps
        # Make a step.
        condsetprev = condsetcurr
        condsetcurr = onestep(
            rngwalk,
            condsetprev,
            X;
            (; rate_std, p_rmadd)...,
            xmin=dgp.x_min,
            xmax=dgp.x_max,
        )

        # Log step.
        push!(condsets, condsetcurr)
        push!(
            dissims,
            round(
                ScoresLiterate.dissim(condset0, condsetcurr, X);
                sigdigits=2,
            ),
        )
    end # for step

    nplots = 16
    fig = Figure(; size=(600, 450))
    grididxs = gridindices(nplots; ncolumns=4)
    for (idx, grididx) in enumerate(grididxs)
        ax = Axis(
            fig[grididx...];
            title=L"d_X(\Psi^{(1)}, \Psi^{(2)}) = %$(dissims[idx])",
            xticks=[0, 1],
            yticks=[0, 1],
        )
        scatter!(ax, X[1, :], X[2, :]; marker='+', color=:grey)
        for cond in condsets[idx]
            poly!(ax, cond; args_poly_condset...)
        end
    end
    display(fig)
    println()

    fig = Figure()
    ax = Axis(fig[1, 1])
    lines!(ax, 1:length(condsets), length.(condsets); label="K")
    lines!(
        ax,
        1:length(dissims),
        dissims;
        label=L"d_X(\Psi^{(1)}, \Psi^{(2)})",
    )
    axislegend(ax; position=:lt)
    display(fig)

    return nothing
end

function doit()
    seed = 2
    rate_coverage_min = 0.8f0

    rngmodel = Random.Xoshiro(seed)
    rngdata = Random.Xoshiro(seed + 1)
    rngwalk = Random.Xoshiro(seed + 2)

    # TODO This
    # jobid = "648728"
    # # A selection was made at this Git commit on 2025-01-20.
    # git = "0d7e7ae4d09e742f23b34394b678b57761fb2576-dirty"
    # seedcs = 1
    # seeddgp = 2
    # dgps, git_dgps =
    #     Experiments.dgps(jobid; seedcs=seedcs, seed=seeddgp, git=git)
    # Main.@infiltrate
    # error("Infiltrated")

    nsteps = 100
    nwalks = 20
    df = DataFrame()
    DX = 2

    @showprogress for _ in 1:20
        condset = getcondset(rngmodel, DX, rate_coverage_min)
        while length(condset) ∉ [1, 2, 4, 9, 20]
            condset = getcondset(rngmodel, DX, rate_coverage_min)
        end
        dgp = draw_model(rngmodel, condset)
        K = length(condset)
        for N in [20, 50, 100, 200, 400]
            # X, y, _ = draw_data(rngdata, dgp, 100)
            # X, y, _ = draw_data_perrule(rngdata, dgp, 100)
            X, y, _ = draw_data_perrule(rngdata, dgp, N; defrulequota=0.33)
            for idwalk in 1:nwalks
                push!(
                    df,
                    merge(
                        (; DX, K, N, idwalk),
                        (;
                            step=0,
                            dissim=ScoresLiterate.dissim(condset, condset, X),
                        ),
                    );
                    cols=:union,
                )
                for step in 1:nsteps
                    error("Have to mutate prev condset_ and not condset")
                    condset_ = MGA.mutate_all_bounds(
                        rngwalk,
                        condset,
                        0.0001f0,
                        dgp.x_min,
                        dgp.x_max,
                    )
                    push!(
                        df,
                        merge(
                            (; DX, K, N, idwalk, step),
                            (;
                                dissim=ScoresLiterate.dissim(
                                    condset,
                                    condset_,
                                    X,
                                ),
                            ),
                        );
                        cols=:union,
                    )
                end # for step
            end # for idwalk
        end # for N
    end

    display(
        AOG.draw(
            AOG.data(@chain df begin
                @by [:DX, :K, :N, :step] begin
                    :dissim_mean = mean(:dissim)
                end
            end) *
            # AOG.mapping(:step, :dissim_mean; color=:idwalk => AOG.nonnumeric) *
            AOG.mapping(
                :step,
                :dissim_mean;
                color=:N => AOG.nonnumeric,
                col=:DX => prettyval(:DX),
                row=:K => prettyval(:K),
            ) *
            AOG.visual(Lines);
            facet=(; linkyaxes=:none),
        ),
    )

    return nothing
end
