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

const N_INTERVALS_MAX = 40

"""
Get a random condset covering `X` with coverage rate at least
`rate_coverage_min`.

Regenerate hyperparameters (i.e. start over) if even after `retries_max` retries
still no condset fulfilling `rate_coverage_min` was found.
"""
function getcondset(rng, X, rate_coverage_min; retries_max=5, verbose=0)
    DX = size(X, 1)
    mean_beta = Float32(rand(rng, Uniform(0.01f0, 0.99f0)))
    rate_var_beta = Float32(rand(rng, Uniform(0.0f0, 1.0f0)))
    spread_min = Float32(rand(rng, Uniform(0.0f0, 0.5f0)))

    vardist = varfromrate(mean_beta, rate_var_beta)
    dist = fit_moments(Beta, mean_beta, vardist)

    rate_coverage = 0.0f0
    retries = 0
    @showprogress enabled = (verbose > 0) for outer retries in 0:retries_max
        condset, rate_coverage, _ = draw_intervals(
            rng,
            DX;
            rate_coverage_min,
            params_spread=(; a=dist.α, b=dist.β),
            spread_min,
            usemmap=false,
            n_intervals_max=N_INTERVALS_MAX,
        )
        if rate_coverage >= rate_coverage_min
            verbose <= 0 || @info "Found condset after $retries retries!"
            fixcondset!(condset, X; minincl=2)
            return condset
        end
    end

    verbose <= 0 ||
        @info "Retried $retries times, starting over with resampled " *
              "hyperparameters …"
    return getcondset(rng, X, rate_coverage_min)
end

"""
- Evaluate the DGP on each test dataset.
- Fit a naive model (predicting the mean) on each train dataset and evaluate it
  on each test dataset.
- Generate 100 model structures at random, complete them by fitting local models
  and mixing weights on each of the the training datasets and then evaluate each
  of those on the test datasets.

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

function analyse(pathresults="data/10-dgps/rand_model_maes/")
    fnames =
        filter(fname -> !occursin(r"#\d+\.jls", fname), readdir(pathresults))
    # We have a total of 200/5 = 40 groups because we run 5 simulations per
    # Slurm array job.
    @assert length(fnames) == 40

    dfall_dgp_comb = DataFrame()
    dfall_comb = DataFrame()
    dfall_naive_comb = DataFrame()
    for fname in fnames
        # fname = fnames[4]
        fpath = pathresults * "/" * fname

        (; key, dfall_dgp, dfall, dfall_naive) = deserialize(fpath)
        # Not sure why this is missing but we can fix it easily.
        dfall_dgp[!, :rcm_dgp] .= key.rate_coverage_min
        dfall_naive[!, :rcm_dgp] .= key.rate_coverage_min

        append!(dfall_dgp_comb, dfall_dgp)
        append!(dfall_comb, dfall)
        append!(dfall_naive_comb, dfall_naive)
    end

    @warn "Disable the :K .< N_INTERVALS_MAX filter when we have the new data"
    @subset! dfall_comb :K .< N_INTERVALS_MAX

    testsetdiffs(dfall_comb)

    for DX in unique(dfall_comb.DX)
        for rcm in unique(dfall_comb.rcm_dgp)
            for K in unique(dfall_comb.K_dgp)
                dfall_dgp = @subset dfall_dgp_comb :DX .== DX .&&
                                       :rcm_dgp .== rcm .&&
                                       :K_dgp .== K
                dfall = @subset dfall_comb :DX .== DX .&&
                                   :rcm_dgp .== rcm .&&
                                   :K_dgp .== K
                dfall_naive = @subset dfall_naive_comb :DX .== DX .&&
                                         :rcm_dgp .== rcm .&&
                                         :K_dgp .== K
                createplots(dfall_dgp, dfall, dfall_naive)
            end
        end
    end

    Main.@infiltrate
    error("Infiltrated")

    return nothing
end

"""
Analyse the MAE difference of models on different test sets.
"""
function testsetdiffs(dfall_comb)
    df_maeranges = @chain dfall_comb begin
        # Compute for each random model the range of MAEs achieved on the test
        # datasets.
        @by [:DX, :K_dgp, :rcm_dgp, :sha_condset, :seeddgp, :seeddata, :nmodel] begin
            :mae_range = maximum(:mae) - minimum(:mae)
        end
        # Get maximum ranges when pooling over the random models.
        @by [:DX, :K_dgp, :rcm_dgp, :sha_condset, :seeddgp, :seeddata] begin
            :mae_range_max = maximum(:mae_range)
        end
    end

    # Do a sanity check whether pooling over DGPs would be OK. Not sure whether
    # this is the correct sanity check, though.
    df_maemax_ranges_per_DXKrcm = @chain df_maeranges begin
        # Get range of maximum ranges when pooling over the DGPs for each
        # (DX,K,rcm) combo.
        @by [:DX, :K_dgp, :rcm_dgp] begin
            :mae_range_max_range =
                maximum(:mae_range_max) - minimum(:mae_range_max)
        end
        @orderby :mae_range_max_range
    end

    # Get maximum ranges when pooling over all DGPs in each (DX, K, rcm)
    # combination.
    df_maeranges_pooldgpsandtrain = @chain df_maeranges begin
        @by [:DX, :K_dgp, :rcm_dgp] begin
            :mae_range_max = maximum(:mae_range_max)
        end
        sort
    end

    @info "Plotting maximum difference between MAE values on different " *
          "test sets for the same random model."

    fig = Figure()
    xlabels = unique(df_maeranges_pooldgpsandtrain.DX)
    ylabels = unique(df_maeranges_pooldgpsandtrain.K_dgp)
    xticks = (collect(1:length(xlabels)), string.(xlabels))
    yticks = (collect(1:length(ylabels)), string.(ylabels))
    ax05 = Axis(
        fig[1, 1];
        xticks=xticks,
        yticks=yticks,
        xlabel=Plots.pretty(:DX),
        ylabel=Plots.pretty(:K),
    )
    ax08 = Axis(fig[1, 2]; xticks=xticks, yticks=yticks)
    xlabeltotick = Dict(xlabels .=> (1:length(xlabels)))
    ylabeltotick = Dict(ylabels .=> (1:length(ylabels)))
    for (ax, rcm_dgp) in [(ax05, 0.5f0), (ax08, 0.8f0)]
        df_ = @chain df_maeranges_pooldgpsandtrain begin
            @subset :rcm_dgp .== rcm_dgp
            @transform :DX = get.(Ref(xlabeltotick), :DX, 0)
            @transform :K_dgp = get.(Ref(ylabeltotick), :K_dgp, 0)
            @select Not(:rcm_dgp)
        end
        heatmap!(ax, df_.DX, df_.K_dgp, df_.mae_range_max)
        for row in eachrow(df_)
            txtcolor = row.mae_range_max > 0.1 ? :black : :white
            text!(
                ax,
                string(round(row.mae_range_max; sigdigits=2));
                position=(row.DX, row.K_dgp),
                color=txtcolor,
                align=(:center, :center),
            )
        end
    end
    Label(fig[0, 1], prettyval(:rate_coverage_min)(0.5); tellwidth=false)
    Label(fig[0, 2], prettyval(:rate_coverage_min)(0.8); tellwidth=false)
    display(fig)
    println()

    return nothing
end

# y = -log10(1 - x)
# -y = log10(1 - x)
# 10^(-y) = 1 - x
# -10^(-y) = x - 1
# -10^(-y) + 1 = x
# let x = 0.4, y = -log10(1 - x), x_ = -10^(-y) + 1
#     @show x, y, x_
# end
const neglog10 = ReversibleScale(
    x -> -log10(1 - x),
    x -> -10^(-x) + 1;
    limits=(0.0f0, 1.0f0 - eps(Float64)),
    name=:neglog10,
)
const neglog = ReversibleScale(
    x -> -log(1 - x),
    x -> -exp(-x) + 1;
    limits=(0.0f0, 1.0f0 - eps(Float64)),
    name=:neglog,
)

"""
Create plots for a group of similar (in some sense) DGPs.
"""
function createplots(df_dgp, df, df_naive)
    set_mytheme!()

    fig1 = Figure(; size=(600, 300))
    ax_ecdf = Axis(fig1[1, 1])
    ax_density = Axis(fig1[1, 2]; yticksvisible=false)
    fig2 = Figure(; size=(600, 300))
    ax_pareto_medianmae = Axis(
        fig2[1, 1];
        yticksvisible=false,
        xlabel="Median MAE",
        ylabel=Plots.pretty(:K),
        # xscale=neglog,
    )
    ax_pareto_minmae = Axis(
        fig2[1, 2];
        yticksvisible=false,
        xlabel="Minimum MAE",
        # xscale=neglog,
    )
    colors = Makie.wong_colors()
    groups = @groupby df [:sha_condset, :seeddgp]

    for (idx, (key, group)) in enumerate(pairs(groups))
        for seeddata in unique(group.seeddata)
            for seeddata_test in unique(group.seeddata_test)
                df_seeddata = (@subset group :seeddata .== seeddata .&&
                               :seeddata_test .== seeddata_test)
                @warn "Consider pooling over seeddata_test here, not sure if sensible"

                ecdfplot!(ax_ecdf, df_seeddata.mae; color=colors[idx])
                @warn "Using suboptimal bandwidth for density, consider CV"
                # TODO use scipy_kde.jl which does bandwidth selection
                density!(
                    ax_density,
                    df_seeddata.mae;
                    color=(colors[idx], 0.3),
                    offset=-idx * 20,
                    # Default is Silverman's rule.
                    # bandwidth=0.007,
                )

                # Add naive model performance.
                df_naive_seeddata =
                    (@subset df_naive :seeddata .== seeddata .&&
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

                # @error "Have to add the df_dgp.mae"
                # df_dgp = (@subset df_dgp :seeddgp .== key.seeddgp .&&
                #                 :sha_condset .== key.sha_condset)
                # Main.@infiltrate

            end
        end
    end

    for (idx, (key, group)) in enumerate(pairs(groups))
        # Pool over training and test sets.
        df_group = @chain group begin
            @by [:K, :nmodel] begin
                :mae_median_over_traintestsets = median(:mae)
                :mae_min_over_traintestsets = minimum(:mae)
            end
        end

        df_dgp_key = @subset df_dgp :seeddgp .== key.seeddgp .&&
                       :sha_condset .== key.sha_condset

        yjitterfactor = 0.03
        for (summary, ax) in
            zip([:median, :min], [ax_pareto_medianmae, ax_pareto_minmae])
            paretofront!(
                ax,
                summary == :median ? df_group.mae_median_over_traintestsets :
                df_group.mae_min_over_traintestsets,
                df_group.K;
                color=colors[idx],
                yjitterfactor,
            )
            # Add the DGP to the Pareto front plot.
            scatter!(
                ax,
                df_dgp_key.mae,
                df_dgp_key.K_dgp .+ rand(nrow(df_dgp_key)) .* yjitterfactor;
                marker=:utriangle,
            )
        end
    end
    display(fig1)
    println()
    display(fig2)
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
