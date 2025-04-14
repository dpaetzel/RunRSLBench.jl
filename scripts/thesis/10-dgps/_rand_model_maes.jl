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
using MLJ
using ProgressMeter
using Random
using Serialization
using SHA
using StatsBase

using RSLModels.Intervals
using RSLModels.Models
using RSLModels.Utils

using RunRSLBench.Plots
using RunRSLBench.Experiments

const dpath_simulateall = datadir("10-dgps", "rand_model_maes")

mae(y, yhat) = mean(abs.(y .- yhat))

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    return serialize(filename, nt)
end

"""
Get a random condset covering `X` with coverage rate at least
`rate_coverage_min`.
"""
function getcondset(rng, X, rate_coverage_min)
    DX = size(X, 1)
    mean_beta = Float32(rand(rng, Uniform(0.01f0, 0.99f0)))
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
function simulate(rngmodels, dgp, dgpmeta)
    nmodels = 100

    DX = dgpmeta.DX
    K = dgpmeta.K
    rcm = dgpmeta.rate_coverage_min

    mae_dgp = Dict()
    df = DataFrame()
    df_dgp = DataFrame()
    df_naive = DataFrame()

    ntdatasets = try
        loaddatasets(dgp, dgpmeta)
    catch e
        @error "Dataset missing for DGP with " *
               "condset SHA $(dgpmeta.sha_condset), " *
               "DGP seed $(dgpmeta.seeddgp) " *
               "at commit $(dgpmeta.git)!"
        rethrow()
    end
    (;
        datas,
        datas_test,
        ntrain,
        ntest,
        seeddata_start,
        seeddata_test_offset,
        mach_stdz,
    ) = ntdatasets
    # Unlock `mach_stdz` so it can be used.
    mach_stdz = restore!(mach_stdz)
    seeddatas = seeddata_start:(seeddata_start + ntrain - 1)

    @info "⏳ Fitting $(ntrain * nmodels) random condset models …"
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
    @info "✅ Fitted models."

    @info "⏳ Eval'ing random condset, mean and DGP models …"
    for data_test in datas_test
        (seeddata_test, (X_test, y_test, _)) = data_test

        # Note that DGP output has to be transformed because y_test was
        # transformed during data generation.
        y_pred = MLJ.transform(mach_stdz, output_mean(dgp, X_test))
        push!(
            df_dgp,
            (;
                seeddata_test,
                mae=mae(y_pred, y_test),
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
                        seeddata=seeddatas[idxdata],
                        seeddata_test,
                        nmodel=idxmodel,
                        K=nrules_ndef(model),
                        # Note that model output must not be transformed because
                        # local models where fitted to y which was already
                        # transformed during data generation.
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
    @info "✅ Eval'ed models."

    return (df_dgp, df, df_naive)
end

function simulategroup(rngmodels, key, group, git_dgps)
    dfall = DataFrame()
    dfall_dgp = DataFrame()
    dfall_naive = DataFrame()
    for row in eachrow(group)
        dgp, dgpmeta = loaddgp(row, git_dgps)
        (df_dgp, df, df_naive) = simulate(rngmodels, dgp, dgpmeta)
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

"""
Variant of `simulategroup` that goes by an integer group index (suitable for
Slurm parallelization).
"""
function simulategroup(idxgroup)
    df, git_dgps = getdgps()
    # Shuffle (but deterministically!) for better time estimates. Cannot shuffle
    # `GroupedDataFrame`s, thus shuffle the data in the first place.
    shuffle!(Random.Xoshiro(1), df)
    groups = groupby(df, [:DX, :rate_coverage_min, :K])

    # Deterministically generate a seed for this group's simulation.
    rngseed = Random.Xoshiro(31)
    seed = rand(rngseed, 0:typemax(Int), idxgroup)[end]

    # `GroupedDataFrame`s can only be indexed by key.
    key = keys(groups)[idxgroup]
    @info "Simulating random model performances for DGP group with " *
          "DX=$(key.DX), rcm=$(key.rate_coverage_min), K=$(key.K)"
    simulategroup(Random.Xoshiro(seed), key, groups[key], git_dgps)

    return nothing
end

function simulateall()
    df, git_dgps = getdgps()

    rngmodels = Random.Xoshiro(31)

    # Shuffle here for a better ETA.
    @showprogress for (key, group) in (pairs((@groupby shuffle(df) [
        :DX,
        :rate_coverage_min,
        :K,
    ])))
        @info "Simulating random model performances for DGP group with " *
              "DX=$(key.DX), rcm=$(key.rate_coverage_min), K=$(key.K)"
        simulategroup(rngmodels, key, group, git_dgps)
    end

    return nothing
end

function analyse(fpath)
    (; key, dfall_dgp, dfall, dfall_naive) = deserialize(fpath)
    createplots(dfall_dgp, dfall, dfall_naive)
    return nothing
end

"""
Create plots for a group of similar (in some sense) DGPs.
"""
function createplots(df_dgp, df, df_naive)
    set_mytheme!()

    fig = Figure(; size=(600, 300))
    ax_ecdf = Axis(fig[1, 1])
    ax_density = Axis(fig[1, 2]; yticksvisible=false)
    colors = Makie.wong_colors()
    groups = @groupby df [:sha_condset, :seeddgp]

    for (idx, (key, group)) in enumerate(pairs(groups))
        @show key
        for seeddata in unique(group.seeddata)
            @show seeddata
            df_seeddata = (@subset group :seeddata .== seeddata)
            ecdfplot!(ax_ecdf, df_seeddata.mae; color=colors[idx])
            density!(
                ax_density,
                df_seeddata.mae;
                color=(colors[idx], 0.3),
                offset=-idx * 20,
                # Default is Silverman's rule.
                # bandwidth=0.007,
            )

            # Add naive model performance.
            df_naive_seeddata = (@subset df_naive :seeddata .== seeddata .&&
                              :sha_condset .== key.sha_condset .&&
                              :seeddgp .== key.seeddgp)
            # Add all `ntrain` many naive models and their respective `ntest`
            # performances to the ECDF plot as a vague highly transparent line.
            vlines!(
                ax_ecdf,
                df_naive_seeddata.mae;
                color=(colors[idx], 0.2),
                linewidth=1,
            )
            # Add the mean of the `ntrain * ntest` naive model performances.
            vlines!(
                ax_ecdf,
                mean(df_naive_seeddata.mae);
                color=colors[idx],
                linewidth=1,
            )
        end
    end
    for ax in [ax_ecdf, ax_density]
        @error "Have to add the df_dgp.mae but only after finishing the runs with the proper scaling"
        # vlines!(ax, df_dgp.mae; color=:grey, linestyle=:dash)
    end
    display(fig)
    println()

    return nothing
end

function createplots_onedgp(df_dgp, df, df_naive)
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
