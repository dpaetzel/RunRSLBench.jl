using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings
using PlotUtils

using DataFrames
using DataFramesMeta
using Distributions
using DrWatson
using LandscapeSimple
using ProgressMeter
using Random
using Serialization
using SHA
using StatsBase

using RSLModels.Intervals
using RSLModels.Models
using RSLModels.Utils

using RunRSLBench.Plots

include("loaddgps.jl")

const dpath_simulateall = datadir("10-dgps", "analyse_mae_scaling")

mae(y, yhat) = mean(abs.(y .- yhat))

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    return serialize(filename, nt)
end

# TODO Extract this to RSLModels.Intervals
function fixcondset!(condset, X; minincl=2)
    DX = dimensions(condset[1])
    # Check M for being problematic (i.e. having rules that match less than 2
    # points).
    M = elemof(X, condset)
    nmatchs = count.(eachcol(M))
    if any(nmatchs .< 2)
        # Indices of the problematic conds.
        idxs = findall(nmatchs .< 2)
        for idx in idxs
            cond = condset[idx]
            # It may happen that more than one fix is required because the
            # interval matches 0 points at first.
            while count(elemof(X, cond)) < 2
                vol = Intervals.volume(cond)
                # Lower and upper bounds if the respective point in X would be
                # included.
                lbounds = min.(cond.lbound, X)
                ubounds = max.(cond.ubound, X)
                vols = vec(prod(ubounds .- lbounds; dims=1))
                delta_vols = vols .- vol
                # Have to filter out 0 deltas because those points lie in the cond
                # already.
                (_, idx_min) = findmin(x -> iszero(x) ? Inf : x, delta_vols)
                # We have to force the bounds to be closed now because of the newly
                # matched point lying *on* the bound.
                cond = Intervals.Interval(
                    lbounds[:, idx_min],
                    ubounds[:, idx_min];
                    lopen=falses(DX),
                    uopen=falses(DX),
                    isdefault=cond.isdefault,
                )
            end

            condset[idx] = cond
        end
    end
    return condset
end

"""
Get a random condset covering `X` with coverage rate at least
`rate_coverage_min`.
"""
function getcondset(rng, X, rate_coverage_min)
    @warn "I changed the `mean_beta` distribution here!"
    DX = size(X, 1)
    mean_beta = Float32(rand(rng, Uniform(0.1f0, 0.9f0)))
    rate_var_beta = Float32(rand(rng, Uniform(0.0f0, 1.0f0)))
    spread_min = Float32(rand(rng, Uniform(0.0f0, 0.5f0)))

    vardist = varfromrate(mean_beta, rate_var_beta)
    dist = fit_moments(Beta, mean_beta, vardist)

    condset, rate_coverage, _ = draw_intervals(
        rng,
        DX;
        rate_coverage_min=rate_coverage_min,
        params_spread=(; a=dist.α, b=dist.β),
        spread_min=spread_min,
        usemmap=false,
        n_intervals_max=10,
    )
    fixcondset!(condset, X; minincl=2)

    return condset
end

"""
```
julia> simulate(loaddgp(99)...)
```
"""
function simulate(dgp, dgpmeta)
    nmodels = 30

    rngmodels = Random.Xoshiro(31)

    DX = dgpmeta.DX
    K = dgpmeta.K
    rcm = dgpmeta.rate_coverage_min

    mae_dgp = Dict()
    df = DataFrame()
    df_dgp = DataFrame()
    df_naive = DataFrame()
    seedsdata = [100, 101, 102]

    ntrain = 3
    ntest = 3
    seeddata_start = 100
    seeddata_test_offset = 1000
    (; datas, datas_test) =
        gendatasets(dgp, ntrain, ntest, seeddata_start, seeddata_test_offset)

    # Fit `nmodels` models to each of `ntrain` datasets.
    models = Matrix{Models.Model}(undef, ntrain, nmodels)
    models_naive = Dict(seeddata => mean(y) for (seeddata, (X, y, M)) in datas)
    for idxdata in axes(models, 1)
        (seeddata, (X, y, M)) = datas[idxdata]

        for idxmodel in axes(models, 2)
            condset = getcondset(rngmodels, X, 0.8f0)
            models[idxdata, idxmodel], _ = fitmodel(condset, X, y)
        end
    end

    # Eval each model on each test dataset.
    for data_test in datas
        (seeddata_test, (X_test, y_test, _)) = data_test

        push!(
            df_dgp,
            (;
                seeddata_test,
                mae=mae(output_mean(dgp, X_test), y_test),
                dgpmeta.sha_condset,
                dgpmeta.seeddgp,
                DX,
                K_dgp=K,
            ),
        )

        for (seeddata, model) in pairs(models_naive)
            push!(
                df_naive,
                (;
                    seeddata,
                    seeddata_test,
                    mae=mae(model, y_test),
                    dgpmeta.sha_condset,
                    dgpmeta.seeddgp,
                    DX,
                    K_dgp=K,
                ),
            )
        end

        for idxdata in axes(models, 1)
            for idxmodel in axes(models, 2)
                model = models[idxdata, idxmodel]
                push!(
                    df,
                    (;
                        seeddata=seedsdata[idxdata],
                        seeddata_test,
                        nmodel=idxmodel,
                        K=nrules_ndef(model),
                        mae=mae(output_mean(model, X_test), y_test),
                        dgpmeta.sha_condset,
                        dgpmeta.seeddgp,
                        DX,
                        K_dgp=K,
                        rcm_dgp=rcm,
                    ),
                )
            end
        end
    end
    return (df_dgp, df, df_naive)
end

function simulategroup(key, group, git_dgps)
    dfall = DataFrame()
    dfall_dgp = DataFrame()
    dfall_naive = DataFrame()
    for row in eachrow(group)
        dgp, dgpmeta = loaddgp(row, git_dgps)
        (df_dgp, df, df_naive) = simulate(dgp, dgpmeta)
        append!(dfall, df)
        append!(dfall_naive, df_naive)
        append!(dfall_dgp, df_dgp)
    end

    fpath = dpath_simulateall * "/" * savename("simulateall", Dict(key), "jls")
    out = (; key, dfall_dgp, dfall, dfall_naive)
    @info "Saving to $fpath …"
    safesave(fpath, out)
    @info "Saved."
end

function simulateall()
    df, git_dgps = getdgps()

    @showprogress for (key, group) in
                      pairs(@groupby df [:DX, :rate_coverage_min, :K])
        simulategroup(key, group, git_dgps)
    end

    return nothing
end

function createplots(df_dgp, df, df_naive)
    fig = Figure(; size=(600, 300))
    ax_ecdf = Axis(fig[1, 1])
    ax_density = Axis(fig[1, 2])
    colors = Makie.wong_colors()
    for (color, seeddata) in enumerate(unique(df.seeddata))
        df_seeddata = (@subset df :seeddata .== seeddata)
        ecdfplot!(
            ax_ecdf,
            df_seeddata.mae;
            color=colors[color],
            colormap=Makie.wong_colors(),
        )
        density!(
            ax_density,
            df_seeddata.mae;
            color=(colors[color], 0.3),
            colormap=Makie.wong_colors(),
        )
        for ax in [ax_ecdf, ax_density]
            df_naive_seeddata = (@subset df_naive :seeddata .== seeddata)
            vlines!(
                ax,
                df_naive_seeddata.mae;
                color=colors[color],
                linestyle=:dot,
            )
        end
    end
    for ax in [ax_ecdf, ax_density]
        vlines!(ax, df_dgp.mae; color=:grey, linestyle=:dash)
    end
    display(fig)
    println()

    return nothing
end
