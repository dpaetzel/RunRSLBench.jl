using Accessors
using AlgebraOfGraphics
using CairoMakie
using Combinatorics
using DataFrames
using DataFramesMeta
using Dates
using Dictionaries
using DrWatson
using KittyTerminalImages
using LaTeXStrings
using MLFlowUtils
using ProgressMeter
using Serialization
using StatsBase

using RunRSLBench.Plots
using RunRSLBench.Utils
using LandscapeSimple

const AOG = AlgebraOfGraphics

include("configsuprb.jl")

const dname = datadir("20-algorithms", "analyse_rundton")

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    return serialize(filename, nt)
end

macro showall(arg)
    return quote
        show(stdout, "text/plain", $(esc(arg)))
    end
end

# TODO Consider to put this into MLFlowUtils
"""
Better types, automatedly. Apply as `mapcols!(parseth, df)` to your `DataFrame`.

Unlikely to yield strange things but always check, e.g. by `show(stdout,
"text/plain", describe(df))`!
"""
function parseth(col)
    if eltype(col) != String
        return col
    end

    colnew = try
        parse.(Int, col)
    catch error
        try
            parse.(Float64, col)
        catch error
            return col
        end
    end
end

function printprogress(
    ndatasets_started,
    nruns_finished;
    ndatasets_total=200,
    m=4,
    nrep=3,
    ntrain=3,
)
    # Print some quick statistics how much data we have so far.
    nrunsper = 2^m * ntrain * nrep
    compl_started =
        round(nruns_finished / (nrunsper * ndatasets_started) * 100; digits=2)
    compl_total =
        round(nruns_finished / (nrunsper * ndatasets_total) * 100; digits=2)
    @info "Assuming m=$m, nrep=$nrep, ntrain=$ntrain, ndatasets_total=$ndatasets_total.\n" *
          "For the $ndatasets_started datasets that runs already started for, " *
          "we're at $compl_started % ($nruns_finished/$(nrunsper * ndatasets_started)).\n" *
          "For the total $ndatasets_total datasets, we're at $compl_total %."
end

function corswith(df, with="duration")
    # Compute all correlations to `duration`. I'm aware that I have to be
    # careful when doing such a thing to not HARK accidentally.
    df_realonly = df[:, eltype.(eachcol(df)) .<: Real]
    cors =
        cor.(
            Ref(Dates.value.(df[:, with]) ./ 1000),
            (eachcol(Float64.(df_realonly))),
        )
    perm = sortperm(cors)
    cors = names(df_realonly)[perm] .=> cors[perm]
    for param in
        filter(x -> occursin(r"params.(?!dgp|study)", x), names(df_realonly))
        display(draw(data(df) * mapping(with, param) * visual(Scatter)))
        println()
    end
end

function loadorfetchdata(mlf, jobid; expname="rundton", reload=false)
    fpath = datadir(
        "sims_pro",
        "analyse_rundton",
        savename("mlfrunsdf", (; jobid), "jls"),
    )
    (; mlfruns, df) = if !reload && isfile(fpath)
        @info "Deserializing existing DataFrame …"
        deserialize(fpath)
    else
        if reload
            @info "Reload requested, loading afresh from MLflow …"
        else
            @info "Serialized DataFrame not found, loading afresh from MLflow …"
        end
        mlfexp = getexperiment(mlf, expname)
        mlfruns = searchruns(
            mlf,
            mlfexp;
            filter="attributes.run_name LIKE \"$(jobid)_%\" AND attributes.status = \"FINISHED\"",
        )
        @info "Loaded $(length(mlfruns)) runs from JobID=$jobid."
        df = runs2df(mlfruns)
        nt = (; mlfruns, df)
        safesave(fpath, nt)
        nt
    end
    return (; mlfruns, df)
end

"""
This is expensive, consider running it in isolation/in the background by doing:

```
julia> fetchhistories("655846")
```
"""
function fetchhistories(mlf, df; dname=dname)
    jobids = get.(split.(df.run_name, "_"), 1, missing)
    if any(jobids .!= jobids[1])
        error("Different JobIDs are not supported yet by `fetchhistories`")
    end
    jobid = jobids[1]
    # TODO Try safesave instead of mkpath & serialize
    mkpath(dname)
    # TODO Load this from disk and check which ones are missing and load only
    # those
    # Each of these @showprogress loops takes ~0.5s * nrow(df) time which is a
    # lot.
    for metric in
        ["alg.diss", "alg.mae", "alg.nrules", "alg.internal.elitist_fitness"]
        runid_dgpsha = @chain df begin
            @subset $"params.algorithm" .== "SupRB"
            @select Cols("run_id", "params.dgp.sha_condset")
        end
        dfmetric = DataFrame()
        @showprogress for row in eachrow(runid_dgpsha)
            local hst = gethistory(mlf, row.run_id, metric)
            dfmetric_run = DataFrame(fill(row, nrow(hst)))
            dfmetric_run = hcat(dfmetric_run, hst)
            append!(dfmetric, dfmetric_run)
        end
        # TODO Deduplicate fname with deserialize below
        serialize(dname * "/$(jobid)_$metric.jls", dfmetric)
    end
end
function fetchhistories(jobid)
    urlmlf = if gethostname() == "anaxagoras"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)
    (; mlfruns, df) = loadorfetchdata(mlf, jobid; reload=true)
    return fetchhistories(mlf, df)
end

"""
Add indices for the DGPs per `K` to be able to grid the plots properly (i.e. for
each combination of `DX`, `K` and `rate_coverage_min`, add an index that counts
DGPs from 1 to some number).
"""
function add_dgpidx(dfhistories)
    seedmaps = @chain dfhistories begin
        @groupby ["params.dgp.DX", "params.dgp.rate_coverage_min", "params.dgp.K"]
        combine(_) do sdf
            # `unique` keeps the order so that the result is still sorted wrt
            # `rate_coverlap`.
            uiae = unique(
                sort(sdf, "params.dgp.rate_overlap")[
                    :,
                    "params.dgp.sha_condset",
                ],
            )
            return (; seedmap=Dict(uiae .=> 1:length(uiae)))
        end
    end
    seedmaps = Dict(
        (
            seedmaps.var"params.dgp.DX" .=>
                seedmaps.var"params.dgp.rate_coverage_min" .=>
                    seedmaps.var"params.dgp.K"
        ) .=> seedmaps.seedmap,
    )
    dfhistories = @transform dfhistories @byrow :idx_dgp =
        seedmaps[($"params.dgp.DX" => $"params.dgp.rate_coverage_min" => $"params.dgp.K")][$"params.dgp.sha_condset"]
    # Sanity check: For each `sha_condset`, the `idx_dgp` should always be the
    # same. Note that this does not check whether `idx_dgp` differs between
    # different `sha_condset` for the same `K`. This is checked by the below
    # more extensive sanity check which is rather expensive to compute.
    @chain dfhistories begin
        @groupby ["params.dgp.sha_condset", "idx_dgp"]
        combine(_) do sdf
            @assert length(unique(sdf.idx_dgp)) == 1
        end
    end
    if false
        # More extensive sanity check but it takes too long to run each time
        # since `sdf` is tens of thousands long.
        @chain dfhistories begin
            @groupby ["params.dgp.K"]
            combine(_) do sdf
                println(nrow(sdf))
                for (row1, row2) in combinations(eachrow(sdf), 2)
                    if row1.var"params.dgp.sha_condset" !=
                       row2.var"params.dgp.sha_condset"
                        @assert row1.var"idx_dgp" != row2.var"idx_dgp"
                    else
                        @assert row1.var"idx_dgp" == row2.var"idx_dgp"
                    end
                end
            end
        end
    end
    return dfhistories
end

function plothistories(
    dfhistories_stats;
    DX=5,
    rcm=0.5,
    metric="alg.nrules",
    statistic="median",
    colorby="params.rule_generation__init__fitness__alpha",
    band=false,
)
    Ks = sort(unique(dfhistories_stats.var"params.dgp.K"))
    idx_dgps = sort(unique(dfhistories_stats.var"idx_dgp"))
    fig = Figure(; size=(900, 600))
    colmin = minimum(dfhistories_stats[:, colorby])
    colmax = maximum(dfhistories_stats[:, colorby])
    colorrange = (colmin, colmax)
    for (idxK, K) in enumerate(Ks)
        for (idx_idx_dgp, idx_dgp) in enumerate(idx_dgps)
            local ax =
                Axis(fig[idxK, idx_idx_dgp]; title="K=$K, DGP#$idx_idx_dgp")
            local dfuiae = @chain dfhistories_stats begin
                @subset $"params.dgp.DX" .== DX
                @subset $"params.dgp.rate_coverage_min" .== rcm
                @subset $"params.dgp.K" .== K
                @subset $"idx_dgp" .== idx_dgp
                @subset $"key" .== metric
                @orderby $"step"
            end
            for idxconfig in unique(dfuiae.var"params.idxconfig")
                local dfuiae_single =
                    @subset dfuiae $"params.idxconfig" .== idxconfig
                if !band
                    lines!(
                        ax,
                        dfuiae_single.var"step",
                        dfuiae_single[:, statistic];
                        colorrange=colorrange,
                        color=only(unique(dfuiae_single[:, colorby])),
                    )
                else
                    band!(
                        ax,
                        dfuiae_single.var"step",
                        dfuiae_single.var"perc25",
                        dfuiae_single.var"perc75";
                        alpha=0.8,
                        # colorrange=colorrange,
                        color=only(
                            Makie.numbers_to_colors(
                                unique(dfuiae_single[:, colorby]),
                                to_colormap(:viridis),
                                identity,
                                Vec2(colorrange),
                                Makie.automatic,
                                Makie.automatic,
                                RGBAf(0, 0, 0, 0),
                            ),
                        ),
                    )
                end
            end
        end
    end
    Colorbar(fig[begin:end, end + 1]; limits=colorrange, label=colorby)
    if !band
        Label(fig[begin - 1, begin:end], "$statistic of $metric")
    else
        Label(fig[begin - 1, begin:end], "25% and 75% Quantiles of $metric")
    end
    return fig
end

"""
SupRB's default fitness function.
"""
function suprbfitness(error_, complexity_, max_genome_length_; alpha=0.3)
    N = max_genome_length_
    cnorm = 1 - complexity_ / N
    beta = 2
    pacc = exp(-beta * error_)
    return ((1 + alpha^2) * pacc * cnorm) / (alpha^2 * pacc + cnorm) * 100
end

# jobid = "644959" # too short, a single config per
# jobid = "645566" # still running 2024-11-26 15:14
# jobid = "645620"
# jobid = "646832" # (Sklearn) DTs and XCSF and only 32 configs but some got OOM
# jobid = "647439" # DTs and XCSF and only 32 configs with more RAM to not OOM
# jobid = "648503" # DTs, XCSF, SupRB, 16 configs
# jobid = "655846" # just SupRB
function analyse(jobid; plots=true, reload=false, secondaryplots=false)
    @warn "Must fix not counting default rule in K"
    urlmlf = if gethostname() == "anaxagoras"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    (; mlfruns, df) = loadorfetchdata(mlf, jobid; reload=reload)

    # Fix types. Unlikely to yield strange things but always check, e.g. by
    # `show(stdout, "text/plain", describe(df))`!
    mapcols!(parseth, df)

    @warn "Throwing away all DX>=9!"
    df = @subset df $"params.dgp.DX" .< 9

    # For more straightforward grids in AOG plots. Don't need it rn.
    df = add_dgpidx(df)
    _df = deepcopy(df)

    df = @chain df begin
        @transform $"metrics.dissimilarity.perrule" =
            $"metrics.dissimilarity" ./ $"metrics.nrules_incldefault"

        # This is simply copied from how SupRB computes it.
        @transform $"params.alg.max_genome_length" =
            $"params.alg.n_rules" .* $"params.alg.n_iter" .+
            $"params.alg.n_initial_rules"

        @transform $"metrics.alg.recomputed.elitist_fitness" =
            suprbfitness.(
                $"metrics.alg.internal.elitist_error",
                $"metrics.alg.internal.elitist_complexity",
                $"params.alg.max_genome_length",
            )

        @transform $"metrics.alg.recomputed.elitist_fitness.error" =
            $"metrics.alg.recomputed.elitist_fitness" .-
            $"metrics.alg.internal.elitist_fitness"
    end

    minrecfiterr = round(
        minimum(df.var"metrics.alg.recomputed.elitist_fitness.error");
        sigdigits=3,
    )
    maxrecfiterr = round(
        maximum(df.var"metrics.alg.recomputed.elitist_fitness.error");
        sigdigits=3,
    )
    @info "SupRB elitist fitness recomputation is within an error of " *
          "[min, max] = [$minrecfiterr, $maxrecfiterr]"

    # Print some progress stats.
    ndatasets_started = length(unique(df.var"params.dgp.sha_condset"))
    nruns_finished = nrow(df)
    printprogress(ndatasets_started, nruns_finished; m=7)

    if secondaryplots
        corswith(df, "duration")
    end

    # Plot duration distribution.
    if plots
        fig = draw(
            data(df) *
            mapping("duration" => (x -> Dates.value(x) / 1000 / 60)) *
            AOG.histogram(; bins=15);
            axis=(; title=join(unique(df.var"params.algorithm"), ", ")),
        )
        display(fig)
        safesave(
            plotsdir(
                "analyse_rundton",
                savename("HistDuration", (; jobid), "pdf"),
            ),
            fig,
        )
        println()
    end

    display(
        draw(
            data(df) *
            visual(BoxPlot) *
            mapping(
                "params.dgp.DX",
                "duration" =>
                    (x -> Dates.value(x) ./ 1000 / 60) => "Duration [min]";
                # color="params.dgp.K" => nonnumeric,
            );
            axis=(;
                xticks=unique(df.var"params.dgp.DX"),
                yscale=log10,
                yticks=[10, 20, 40, 80, 160, 320],
            ),
        ),
    )
    println()
    dfdurations = @chain df begin
        @transform :duration =
            convert.(Float64, Dates.value.(:duration)) ./ 1000 ./ 60
        @by ["params.dgp.DX"] begin
            :mean_duration = mean(:duration)
            :median_duration = median(:duration)
            :perc25_duration = quantile(:duration, 0.25)
            :perc75_duration = quantile(:duration, 0.75)
            :perc10_duration = quantile(:duration, 0.1)
            :perc90_duration = quantile(:duration, 0.9)
        end
    end

    analysehistory = false
    if analysehistory
        # Much too expensive to do every time.
        if false
            fetchhistories(mlf, df)
        else
            @warn "Using old alg.*.jls. If you passed `reload`: This does not yet " *
                  "have any effect on alg.*.jls and the history data will be " *
                  "outdated!"
        end
        # dfdiss = deserialize(dname * "/dfdiss.jls")
        # dfmae = deserialize(dname * "/dfmae.jls")
        # dfnrules = deserialize(dname * "/dfnrules.jls")
        # TODO New interface:
        dfdiss = deserialize(dname * "/$(jobid)_alg.diss.jls")
        dfmae = deserialize(dname * "/$(jobid)_alg.mae.jls")
        dfnrules = deserialize(dname * "/$(jobid)_alg.nrules.jls")
        dfinternalelitistfitness =
            deserialize(dname * "/$(jobid)_alg.internal.elitist_fitness.jls")

        # This is a very ugly solution but ain't got no time right now.
        # TODO Sanity check this
        dfdiss = sort(dfdiss, Not("value"))
        dfnrules = sort(dfnrules, Not("value"))
        dfdissnorm = deepcopy(dfdiss)
        dfdissnorm.value = dfdiss.value ./ dfnrules.value
        dfdissnorm.key = fill("alg.diss.perrule", nrow(dfdissnorm))

        dfdiss = innerjoin(dfdiss, df; on=["run_id", "params.dgp.sha_condset"])
        dfmae = innerjoin(dfmae, df; on=["run_id", "params.dgp.sha_condset"])
        dfnrules =
            innerjoin(dfnrules, df; on=["run_id", "params.dgp.sha_condset"])
        dfdissnorm =
            innerjoin(dfdissnorm, df; on=["run_id", "params.dgp.sha_condset"])
        dfinternalelitistfitness = innerjoin(
            dfinternalelitistfitness,
            df;
            on=["run_id", "params.dgp.sha_condset"],
        )
        dfhistories =
            vcat(dfdiss, dfmae, dfnrules, dfdissnorm, dfinternalelitistfitness)

        # For each iteration on each dataset, stats of distribution of the 9 results
        # (nreps=3, ntrain=3) obtained.
        # TODO Consider to also pool DGPs (5 for each K) but only if there are not
        # massive differences between them
        dfhistories_stats = @chain dfhistories begin
            @subset $"params.dgp.rate_coverage_min" .== 0.5
            # Group by DGP and HP configuration. Then group by metric (`"key"`) and
            # algorithm step.
            @by [
                "params.dgp.DX",
                "params.dgp.K",
                "params.dgp.rate_coverage_min",
                "params.dgp.sha_condset",
                "idx_dgp",
                "params.idxconfig",
                "key",
                "step",
                # Add all the changeable HPs as well for later access (we inherently
                # group by these already due to grouping by `params.idxconfig`).
                string.(
                    keys(
                        # TODO Change this to "params.alg" after rundton was run
                        # once more
                        prefixnt(
                            hpsvary(SupRB, "default", (;), 300).hps_vary,
                            "params.",
                        ),
                    )
                )...,
            ] begin
                :median = median(:value)
                :mean = mean(:value)
                :perc25 = quantile(:value, 0.25)
                :perc75 = quantile(:value, 0.75)
            end
            @orderby :step
        end

        # Plot histories.
        if plots
            statistic = "median"
            for colorby in [
                "params.rule_generation__mutation__sigma_factor",
                "params.rule_generation__init__fitness__alpha",
            ]
                for metric in [
                    "alg.nrules",
                    "alg.mae",
                    "alg.diss",
                    "alg.diss.perrule",
                    "alg.internal.elitist_fitness",
                ]
                    statpretty = uppercase(statistic[1]) * statistic[2:end]
                    # Remove the "alg." prefix and make uppercase.
                    metricpretty = uppercase(metric[5]) * metric[6:end]
                    fig = plothistories(
                        dfhistories_stats;
                        (; colorby, metric, statistic)...,
                    )
                    display(fig)
                    println()
                    safesave(
                        plotsdir(
                            "analyse_rundton",
                            savename(
                                "$statpretty$metricpretty",
                                (; jobid, colorby),
                                "pdf",
                            ),
                        ),
                        fig,
                    )
                    fig = plothistories(
                        dfhistories_stats;
                        band=true,
                        (; colorby, metric)...,
                    )
                    display(fig)
                    println()
                    safesave(
                        plotsdir(
                            "analyse_rundton",
                            savename(
                                "Band$metricpretty",
                                (; jobid, colorby),
                                "pdf",
                            ),
                        ),
                        fig,
                    )
                end
            end
        end
    end # if analyehistories

    # Plot correlation between dissimilarity and the fitness__alpha parameter.
    if plots
        for param in [
            "params.alg.rule_generation__init__fitness__alpha",
            "params.alg.rule_generation__mutation__sigma_factor",
        ]
            for rcm in unique(df.var"params.dgp.rate_coverage_min")
                for metric in [
                    "metrics.dissimilarity",
                    "metrics.nrules_nondefault",
                    "metrics.mae",
                    "metrics.dissimilarity.perrule",
                ]
                    @warn "May have to test correlation without the outlier as well or build better model"
                    try
                        fig = draw(
                            data(
                                @subset df $"params.dgp.rate_coverage_min" .==
                                           rcm
                            ) *
                            mapping(
                                metric,
                                param;
                                col="params.dgp.DX" => nonnumeric,
                                row="params.dgp.K" => nonnumeric,
                                color="idx_dgp" => nonnumeric,
                            ) *
                            (visual(Scatter; marker='+') + linear());
                            facet=(; linkxaxes=:none),
                            figure=(; size=(900, 600), title="rcm=$rcm"),
                        )
                        display(fig)
                        println()
                        safesave(
                            plotsdir(
                                "analyse_rundton",
                                savename(
                                    "ScatterCorrelationToFitnessAlpha",
                                    (; jobid, metric, rcm),
                                    "pdf",
                                ),
                            ),
                            fig,
                        )
                    catch except
                        @error "Could not plot $metric correlations for " *
                               "rcm=$rcm, likely due to too little data " *
                               "(probably one subset with length 1)\n" *
                               "`df` grouped by DX, rcm, K, idx_dgp yields " *
                               "groups of these lengths:\n" *
                               string(
                                   @chain df begin
                                       @subset $"params.dgp.rate_coverage_min" .==
                                               rcm
                                       @by [
                                           "params.dgp.DX",
                                           "params.dgp.K",
                                           "idx_dgp",
                                       ] begin
                                           $"nrow" = length($"params.dgp.DX")
                                       end
                                   end
                               )
                    end
                end # for param in …
            end # for metric in …
        end # for rcm in …
    end # if plots

    if plots
        # Convscore vs K.
        corKconvscore = cor(df.var"params.dgp.K", df.var"metrics.convscore")
        fig = draw(
            data(df) *
            mapping("params.dgp.K", "metrics.convscore") *
            # mapping("params.dgp.rate_overlap", "metrics.convscore") *
            # mapping("params.dgp.rate_overlap", "params.dgp.K") *
            (visual(Scatter) + linear());
            figure=(; title="cor(K, convscore) = $corKconvscore"),
        )
        display(fig)
        println()
    end # if plots

    # Not required after `params.alg.` prefix was intro'd.
    # @warn "Remove `params = …` after intro'ing `params.alg.` prefix"
    # params = filter(
    #     n ->
    #         startswith(n, "params.") &&
    #             !startswith(n, "params.dgp.") &&
    #             !startswith(n, "params.study.") &&
    #             n != "params.hash_params",
    #     names(df),
    # )

    dgpgrouping = [
        "params.dgp.DX",
        "params.dgp.rate_coverage_min",
        "params.dgp.K",
        "params.dgp.sha_condset",
        "idx_dgp",
    ]
    # Collapse the 3x3 runs per config, keep the elitist fitness's median as the
    # metric.
    dffitnessstats = @chain df begin
        # @by vcat(dgpgrouping, params) begin
        @by Cols(dgpgrouping, r"params\.alg\.", "params.idxconfig") begin
            $"metrics.dgp.rmse.median" = median($"metrics.dgp.rmse")
            $"metrics.alg.internal.elitist_fitness.median" =
                median($"metrics.alg.internal.elitist_fitness")
            $"metrics.alg.internal.elitist_complexity.median" =
                median($"metrics.alg.internal.elitist_complexity")
            $"metrics.alg.internal.elitist_error.median" =
                median($"metrics.alg.internal.elitist_error")
            $"metrics.alg.internal.elitist_fitness.IQR_rel" =
                (
                    quantile($"metrics.alg.internal.elitist_fitness", 0.75) .- quantile(
                        $"metrics.alg.internal.elitist_fitness",
                        0.25,
                    )
                ) ./ median($"metrics.alg.internal.elitist_fitness")
        end
    end
    # @info "Highest relative IQR of elitist fitness: $(maximum(dffitnessstats.IQRrel))"
    # @info "Lowest relative IQR of elitist fitness: $(minimum(dffitnessstats.IQRrel))"

    # Rescale medians by minimum and maximum median on respective DGP. First,
    # get the minimum and maximum median per DGP, then join that with the
    # `dffitnessstats` DataFrame (resulting in repeating those values as often
    # as needed). Then, compute a relative median.
    dffitnessstats = innerjoin(
        dffitnessstats,
        (@by dffitnessstats dgpgrouping begin
            $"metrics.alg.internal.elitist_fitness.median.min_perdgp" =
                minimum($"metrics.alg.internal.elitist_fitness.median")
            $"metrics.alg.internal.elitist_fitness.median.max_perdgp" =
                maximum($"metrics.alg.internal.elitist_fitness.median")
        end);
        on=dgpgrouping,
    )
    # Adding the relative median is now simple.
    dffitnessstats = @chain dffitnessstats begin
        @transform $"metrics.alg.internal.elitist_fitness.median.minmax_perdgp" =
            (
                $"metrics.alg.internal.elitist_fitness.median" .-
                $"metrics.alg.internal.elitist_fitness.median.min_perdgp"
            ) ./ (
                $"metrics.alg.internal.elitist_fitness.median.max_perdgp" .-
                $"metrics.alg.internal.elitist_fitness.median.min_perdgp"
            )
        @transform $"metrics.dgp.suprbfitness" =
            suprbfitness.(
                $"metrics.dgp.rmse.median",
                $"params.dgp.K",
                $"params.alg.max_genome_length",
            )

        @transform $"metrics.alg.internal.elitist_fitness.median.suprbfitnessrelative_perdgp" =
            $"metrics.alg.internal.elitist_fitness.median" ./
            $"metrics.dgp.suprbfitness"

        @transform $"metrics.alg.internal.elitist_fitness.median.gt_dgpsuprbfitness" =
            $"metrics.alg.internal.elitist_fitness.median" .>
            $"metrics.dgp.suprbfitness"
    end

    # Compute the highest average fitness config by averaging fitnesses over
    # DGPs (i.e. adding a 6th “pseudo DGP” whose fitness values are the averages
    # of the other fitness values).
    idx_dgp_pseudo = maximum(dffitnessstats.idx_dgp) + 1
    dffitnesssum = @chain dffitnessstats begin
        # 4 * 2 * 5 * 32
        @groupby [
            "params.dgp.DX",
            "params.dgp.rate_coverage_min",
            "params.dgp.K",
            "params.idxconfig",
        ]
        @combine begin
            $"metrics.alg.internal.elitist_fitness.median.suprbfitnessrelative_perdgp" =
                sum(
                    $"metrics.alg.internal.elitist_fitness.median.suprbfitnessrelative_perdgp",
                ) / length(
                    $"metrics.alg.internal.elitist_fitness.median.suprbfitnessrelative_perdgp",
                )
            $"idx_dgp" = idx_dgp_pseudo
        end
    end
    # Add the rest of the metadata. I would expect this to be around 1/5 as
    # large as dffitnessstats because we only have idx_dgp=7 and not 1:5.
    dffitnesssum = innerjoin(
        dffitnesssum,
        unique(
            @select dffitnessstats Not(
                r"metrics\..*",
                # r"params.alg\..*",
                "idx_dgp",
                "params.dgp.sha_condset",
            )
        );
        on=[
            "params.dgp.DX",
            "params.dgp.rate_coverage_min",
            "params.dgp.K",
            "params.idxconfig",
            # "idx_dgp",
        ],
    )
    dffitnessstats_ = deepcopy(dffitnessstats)
    append!(dffitnessstats, dffitnesssum; cols=:union)

    # Sort the configurations for each `DX, rcm, K` combination by the mean
    # fitness over the 5 DGPs considered. This should result in the last column
    # in the heatmap to be a nice color gradient.
    dffitnessstats = @chain dffitnessstats begin
        @groupby ["params.dgp.DX", "params.dgp.rate_coverage_min", "params.dgp.K"]
        combine(_) do sdf
            # Sort by idxconfig first to get the correct permutation.
            sdf_idxdgp7_sorted = sort(
                (@subset sdf :idx_dgp .== idx_dgp_pseudo),
                "params.idxconfig",
            )
            # A vector of indices into `sort((@subset sdf :idx_dgp .== 7),
            # "params.idxconfig"` such that accessing that DataFrame in order at
            # those indices the result is sorted wrt the metric.
            sortperm_idxconfig = sortperm(
                sdf_idxdgp7_sorted,
                "metrics.alg.internal.elitist_fitness.median.suprbfitnessrelative_perdgp",
            )
            # This is necessary if `"params.idxconfig"` is not simply
            # 1:something but may contain holes. `sortmap[i]` now tells us where
            # index `i` should go so that the result is sorted wrt the metric.
            sortmap = Dict(
                sdf_idxdgp7_sorted[sortperm_idxconfig, "params.idxconfig"] .=> sdf_idxdgp7_sorted[:, "params.idxconfig"],
            )

            return @transform sdf $"params.idxconfig.sorted" =
                get.(Ref(sortmap), $"params.idxconfig", missing)
        end
    end

    if plots
        for DX in unique(dffitnessstats.var"params.dgp.DX")
            for rcm in unique(dffitnessstats.var"params.dgp.rate_coverage_min")
                try
                    fig = draw(
                        data(
                            @chain dffitnessstats begin
                                @subset $"params.dgp.DX" .== DX
                                @subset $"params.dgp.rate_coverage_min" .==
                                        rcm
                            end
                        ) *
                        mapping(
                            "idx_dgp",
                            "params.idxconfig.sorted",
                            "metrics.alg.internal.elitist_fitness.median.suprbfitnessrelative_perdgp";
                            layout="params.dgp.K" => nonnumeric,
                        ) *
                        visual(Heatmap);
                        figure=(; title="DX=$DX, rcm=$rcm"),
                        axis=(;
                            xticks=(
                                minimum(dffitnessstats.var"idx_dgp"):maximum(
                                    dffitnessstats.var"idx_dgp",
                                ),
                                vcat(
                                    string.(
                                        minimum(dffitnessstats.var"idx_dgp"):(maximum(
                                            dffitnessstats.var"idx_dgp",
                                        ) - 1)
                                    ),
                                    L"\mu",
                                ),
                            )
                        ),
                    )
                    display(fig)
                    println()
                catch except
                    if occursin(
                        r"reducing over an empty collection is not allowed",
                        sprint(showerror, except),
                    )
                        #     || occursin(
                        #     r"Found duplicate x/y coordinates",
                        #     sprint(showerror, except),
                        # )
                        @error "Some group is too small for (DX=$DX, rcm=$rcm), skipping …"
                    else
                        rethrow()
                    end
                end
            end # for rcm in …
        end # for DX in …
    end # if plots

    if plots
        for DX in unique(dffitnessstats.var"params.dgp.DX")
            for rcm in unique(dffitnessstats.var"params.dgp.rate_coverage_min")
                dffitnessstats_ = @chain dffitnessstats begin
                    @subset $"params.dgp.DX" .== DX
                    @subset $"params.dgp.rate_coverage_min" .== rcm
                end
                try
                    fig = draw(
                        data(dffitnessstats_) *
                        mapping(
                            "idx_dgp",
                            "params.idxconfig.sorted",
                            # "metrics.alg.internal.elitist_fitness.median.suprbfitnessrelative_perdgp";
                            "metrics.alg.internal.elitist_fitness.median.gt_dgpsuprbfitness" => "Fitness(elitist) > Fitness(DGP)";
                            layout="params.dgp.K" => nonnumeric,
                        ) *
                        # Doesn't solve it, apparently?
                        # visual(Heatmap; colorrange=(true, false));
                        visual(Heatmap);
                        figure=(; title="DX=$DX, rcm=$rcm"),
                    )
                    display(fig)
                    println()
                catch except
                    if occursin(
                        r"reducing over an empty collection is not allowed",
                        sprint(showerror, except),
                    ) || occursin(
                        r"Can't interpolate in a range where cmin == cmax. This " *
                        "can happen, for example, if a colorrange is set automatically " *
                        "but there's only one unique value present.",
                        sprint(showerror, except),
                    )
                        @error "Some group is too small for (DX=$DX, rcm=$rcm), skipping …"
                        try
                            display(
                                @chain dffitnessstats_ begin
                                    @by ["params.dgp.K"] begin
                                        :min = minimum(
                                            $"metrics.alg.internal.elitist_fitness.median.gt_dgpsuprbfitness",
                                        )
                                        :max = maximum(
                                            $"metrics.alg.internal.elitist_fitness.median.gt_dgpsuprbfitness",
                                        )
                                        :nrow = length("params.dgp.K")
                                    end
                                end
                            )
                        catch _
                            @error "(Can't even summarize min/max/nrow for this config.)"
                        end
                    else
                        rethrow()
                    end
                end
            end # for rcm in …
        end # for DX in …
    end # if plots

    Main.@infiltrate
    error("Infiltrated")

    # For each DGP, lookup the configuration with the highest elitist fitness
    # median (over 3x3 runs) and create a DataFrame containing these configs.
    #
    # This is problematic because it could be that the best config isn't a
    # clear-cut winner and there may be some config that “works for all the DGPs
    # for one K” even if the median winners do not agree.
    if false
        dfbestconfigidxs = @chain dffitnessstats begin
            @by dgpgrouping begin
                $"params.idxconfig.highestmedian" =
                    $"params.idxconfig"[argmax($"median")]
            end
        end
        dfbestconfigs = innerjoin(
            df,
            dfbestconfigidxs;
            on=vcat(
                dgpgrouping,
                ["params.idxconfig" => "params.idxconfig.highestmedian"],
            ),
        )
        # Collapse all metrics to their medians.
        metrics = filter(x -> occursin(r"^metrics\.", x), names(dfbestconfigs))
        dfbestconfigs = @chain dfbestconfigs begin
            @groupby vcat(dgpgrouping, params)
            combine(metrics .=> median .=> (*).(metrics, Ref(".median")))
        end
        sort!(dfbestconfigs)
        # Remove stuff that is the same for all.
        prettyprint = @select dfbestconfigs Not(
            "params.dgp.DX",
            "params.dgp.rate_coverage_min",
            "params.dgp.sha_condset",
            "params.early_stopping_patience",
            "params.verbose",
            "params.rule_generation__delay",
        )
    end

    # I need ranks and not just the best for each.

    Main.@infiltrate
    error("Infiltrated")

    # TODO Becomes unnecessary when we have the `idxconfig` column
    # Compile a list of the parameter names in order to group by
    # parametrization.
    return
    params = filter(
        n ->
            startswith(n, "params.") &&
                !startswith(n, "params.dgp.") &&
                !startswith(n, "params.study.") &&
                n != "params.hash_params",
        names(df),
    )
    push!(params, "params.study.seedtrain")
    # push!(params, "params.study.idx_rep")

    # For each condset and parametrization, compute the mean MAE over
    # repetitions. (Note how `params.study.idx_rep` is not part of `params`.)
    df_statsoverreps = @chain df begin
        # @groupby reduce(vcat, [["params.dgp.sha_condset"], params])
        @groupby [
            "params.dgp.sha_condset",
            "params.idxconfig",
            "params.algorithm",
            "params.study.seedtrain",
        ]
        combine(_) do sdf
            if compl_total == 1
                @assert nrow(sdf) == nrep
            end
            return (;
                var"stats.nruns"=nrow(sdf),
                var"stats.mean_mae"=mean(sdf.var"metrics.mae"),
                var"stats.std_mae"=std(sdf.var"metrics.mae"),
                var"stats.mean_nrules"=mean(sdf.var"metrics.nrules"),
                var"stats.std_nrules"=std(sdf.var"metrics.nrules"),
                # Add all the other stuff that we want to keep.
                #
                # Note that we can use `first` because these are the same for
                # all repetitions.
                var"metrics.dgp.mae"=first(sdf.var"metrics.dgp.mae"),
                var"params.dgp.K"=parse(Int, first(sdf.var"params.dgp.K")),
                var"params.dgp.DX"=parse(Int, first(sdf.var"params.dgp.DX")),
                var"params.dgp.rate_coverage_min"=parse(
                    Float32,
                    first(sdf.var"params.dgp.rate_coverage_min"),
                ),
            )
        end
        # Only necessary if `compl_total < 1`.
        @subset $"stats.nruns" .> 1
    end

    if false
        # I think the next part computes Pareto front hypervolumes where the front
        # is defined by `mae` and `nrules` and the set is the set of all configs for
        # `DX, K, rcm` or something.
        @chain df_statsoverreps begin
            @groupby ["params.algorithm"]
            combine(_) do sdf
                @info "$(sdf.var"params.algorithm"[1]): Look at the SDs of MAE " *
                      "and nrules (over repetitions):\n" *
                      string(describe(@select sdf $(r"^stats\.std.*")))
            end
        end

        df_hypervols = DataFrame()
        for alg in unique(df_statsoverreps.var"params.algorithm")
            for DX in unique(df_statsoverreps.var"params.dgp.DX")
                for K in unique(df_statsoverreps.var"params.dgp.K")
                    for rcm in unique(
                        df_statsoverreps.var"params.dgp.rate_coverage_min",
                    )
                        local df_ =
                            @subset df_statsoverreps $"params.algorithm" .==
                                                     alg .&&
                                                     $"params.dgp.DX" .==
                                                     DX .&&
                                                     $"params.dgp.K" .== K .&&
                                                     $"params.dgp.rate_coverage_min" .==
                                                     rcm
                        if plots
                            fig = Figure()
                            Label(
                                fig[1, 1:3],
                                LaTeXString(
                                    alg *
                                    ", " *
                                    prettyval(:DX, DX) *
                                    ", " *
                                    prettyval(:K, K) *
                                    ", " *
                                    prettyval(:rate_coverage_min, rcm),
                                ),
                            )
                            draw!(
                                fig[2, 1:3],
                                data(df_) *
                                mapping(
                                    "stats.mean_mae",
                                    "stats.mean_nrules";
                                    marker="params.study.seedtrain",
                                    layout="params.dgp.sha_condset" =>
                                        x -> first(x, 6),
                                    bestx="metrics.dgp.mae",
                                    besty="params.dgp.K",
                                ) *
                                visual(ParetoFront);
                                facet=(; linkyaxes=:none, linkxaxes=:none),
                            )
                            display(fig)
                            println()

                            safesave(
                                plotsdir(
                                    "analyse_rundton",
                                    savename("Pareto", (; DX, K, rcm), "pdf"),
                                ),
                                fig,
                            )
                        end # if plots

                        # How often each exact combination of `stats.mean_mae` and
                        # `stats.mean_nrules` occurs for each DGP.
                        @chain df_ begin
                            @groupby "params.dgp.sha_condset"
                            combine(_) do sdf
                                return combine(
                                    groupby(
                                        sdf,
                                        [
                                            "stats.mean_mae",
                                            "stats.mean_nrules",
                                        ],
                                    ),
                                    nrow,
                                )
                            end
                            @orderby :nrow
                        end

                        @info "Computing hypervolumes between mean DGP prediction " *
                              "model and pareto front …"
                        df_hypervols_ = @chain df_ begin
                            @groupby [
                                "params.dgp.sha_condset",
                                "params.study.seedtrain",
                            ]
                            combine(_) do sdf
                                # Get all non-dominated pairs of mean MAE and mean
                                # nrules.
                                xs = sdf.var"stats.mean_mae"
                                ys = sdf.var"stats.mean_nrules"
                                vs = collect(zip(xs, ys))
                                domd = dominated(vs)
                                xs = xs[.!domd]
                                ys = ys[.!domd]

                                mae_dgp = sdf.var"metrics.dgp.mae"[1]
                                nrules_dgp = sdf.var"params.dgp.K"[1]

                                # Compute hypervolume between DGP and those pairs. Can
                                # take first index because the these columns are the
                                # same value repeated.
                                hypervol = stepintegral(
                                    xs,
                                    ys;
                                    ref=(mae_dgp, nrules_dgp),
                                )

                                # Next check whether the DGP dominates all (this is only
                                # important if the hypervolume is 0 due to DGP and all
                                # items lying on the same axis-parallel line).
                                push!(xs, mae_dgp)
                                push!(ys, nrules_dgp)
                                vs = collect(zip(xs, ys))
                                domd = dominated(vs)
                                dgpnondomd = !domd[end]

                                return (; hypervol, dgpnondomd)
                            end
                            @transform :alg = alg
                            @transform :DX = DX
                            @transform :K = K
                            @transform :rate_coverage_min = rcm
                        end
                        # Reorder columns.
                        df_hypervols_ = df_hypervols_[
                            :,
                            Cols(
                                [:DX, :rate_coverage_min, :K, :alg],
                                Not(:DX, :rate_coverage_min, :K),
                            ),
                        ]
                        append!(df_hypervols, df_hypervols_)
                        # @info "Look at hypervolumes between the DGP model and the pareto front:\n" *
                        #       string(dfs_hypervols[(DX, K, rcm)])
                    end
                end
            end
        end

        for alg in unique(df_hypervols.alg)
            local fig = Figure()
            Label(fig[1, 1], alg)
            local plt =
                data(@subset df_hypervols :K .< 20 .&& :alg .== alg) *
                mapping(
                    :K,
                    :hypervol;
                    col=:DX => prettyval(:DX),
                    row=:rate_coverage_min => prettyval(:rate_coverage_min),
                    # color="params.study.seedtrain",
                ) *
                (
                    # visual(BoxPlot) +
                    linear() + visual(Scatter; marker='+')
                )
            subfig = fig[2:5, 1:3]
            local ag = draw!(subfig, plt)
            legend!(subfig, ag; orientation=:horizontal, tellheight=true)
            display(fig)
            println()
        end

        df_cors = @chain df_hypervols begin
            @groupby [:DX, :rate_coverage_min, :alg]
            combine(_) do sdf
                return (; var"cor.K.hypervol"=cor(sdf.K, sdf.hypervol))
            end
        end
        @info "Pearson correlation between K and hypervolume for each combination " *
              "of DX and rate_coverage_min:\n" *
              string(sort(df_cors, [:rate_coverage_min, :DX, :alg]))
    end # disabled mae/nrules Pareto front/hypervolume code

    if false
        mlfrun = mlfruns[1]
        diss = gethistory(mlf, mlfrun, "alg.diss")
        nrules = gethistory(mlf, mlfrun, "alg.nrules")
        mae = gethistory(mlf, mlfrun, "alg.mae")
        dfmetrics = vcat(diss, mae, nrules)

        data(@orderby dfmetrics :step) *
        mapping(:step, :value; color=:key) *
        visual(Lines) |>
        draw |>
        display
    end

    Main.@infiltrate
    error("Infiltrated")

    # HERE
    # This was serialized as "dfdiss.jls".
    if false
        runid_dgpsha = @chain df begin
            @subset $"params.dgp.DX" .== "5"
            @subset $"params.dgp.K" .== "2"
            @subset $"params.dgp.rate_coverage_min" .== "0.8"
            @subset $"params.algorithm" .== "SupRB"
            @select Cols("run_id", "params.dgp.sha_condset")
        end
        dfdiss = DataFrame()
        @showprogress for row in eachrow(runid_dgpsha)
            local hst = gethistory(mlf, row.run_id, "alg.diss")
            local df = DataFrame(fill(row, nrow(hst)))
            df = hcat(df, hst)
            append!(dfdiss, df)
        end
    end

    # NEXT Add colors by values of the SupRB parameters? Can do a join using run_id and df?!

    display(draw(data(dfdiss) * mapping(:step, :value) * visual(Lines)))

    return nothing
end

function gethistory(mlf, mlfrun::MLFlowRun, key)
    return gethistory(mlf, mlfrun.info.run_id, key)
end

function gethistory(mlf, runid, key)
    endpoint = "metrics/get-history"
    response = MLFlowClient.mlfget(mlf, endpoint; run_id=runid, metric_key=key)
    vals = get(response, "metrics", missing)
    return if ismissing(vals)
        @warn "No history for that metric, did you provide it correctly? " *
              "Recall that `gethistory` requires the name without the " *
              "`metrics.` prefix"
        DataFrame()
    else
        DataFrame(vals)
    end
end

function dominates(va, vb; compare=(<))
    # Ensure the input vectors have the same length.
    if length(va) != length(vb)
        throw(ArgumentError("Vectors must have the same length"))
    end

    for (a, b) in zip(va, vb)
        if !compare(a, b)
            return false
        end
    end
    return true
end

"""
`vs[.!dominated(vs)]` are the non-dominated items in `vs`. This function returns
a `BitVector` that indexes into `vs` and that is 1 for each dominated item.
"""
function dominated(vs; compare=(<))
    # Set of indexes into `vs` that point to non-dominated objects.
    domd = falses(length(vs))
    # Go over all indexes.
    for idxa in 1:length(vs)
        # Check whether the object at this index is dominated.
        for idxb in 1:length(vs)
            if idxa == idxb || domd[idxa]
                continue
            elseif dominates(vs[idxb], vs[idxa]; compare=compare)
                domd[idxa] = true
            end
        end
    end
    return domd
end

@recipe(ParetoFront) do scene
    return Attributes(;
        bestx=nothing,
        besty=nothing,
        compare=(<),
        marker=:auto,
    )
end

function Makie.plot!(
    pfront::ParetoFront{
        <:Tuple{AbstractVector{<:Real},AbstractVector{<:Real}},
    },
)
    x = pfront[1][]
    y = pfront[2][]
    compare = pfront.compare[]
    bestx = pfront.bestx[]
    besty = pfront.besty[]
    marker = pfront.marker[]

    # Sort for later stairs plot.
    perm = sortperm(x)
    x = x[perm]
    y = y[perm]

    # 2D vectors that represent the objects' values in the 2 dimensions.
    vs = collect(zip(x, y))

    # Set of indexes into `vs` that point to non-dominated objects.
    dominated_ = dominated(vs)

    sct = scatter!(pfront, x[.!dominated_], y[.!dominated_]; marker=marker)
    stairs!(
        pfront,
        x[.!dominated_],
        y[.!dominated_];
        color=sct.color,
        linestyle=:dash,
    )
    scatter!(
        pfront,
        x[dominated_],
        y[dominated_];
        marker=marker,
        alpha=0.5,
        color=sct.color,
    )

    if !isnothing(bestx) && !isnothing(besty)
        # Most of the time this is a single value repeated often but just be careful.
        bestxy = unique(zip(bestx, besty))
        # `unzip`, see https://stackoverflow.com/a/53645744 .
        bestx, besty =
            map(x -> getfield.(bestxy, x), fieldnames(eltype(bestxy)))
        scatter!(pfront, float(bestx), float(besty); marker=marker)
    end

    return nothing
end

struct AesParetoBest <: AOG.Aesthetic end

function AOG.aesthetic_mapping(::Type{ParetoFront}, ::AOG.Normal, ::AOG.Normal)
    return dictionary([
        1 => AOG.AesX,
        2 => AOG.AesY,
        :bestx => AesParetoBest,
        :besty => AesParetoBest,
        :marker => AOG.AesMarker,
    ])
end

# This passthrough is apparently required, I get a dispatch error otherwise (but
# I did not found it documented anywhere). (AOG's code does passthrough for
# `AesContourColor`, `AesABIntercept` and `AesABSlope` as well)
AOG.full_rescale(data, aes::Type{AesParetoBest}, scale::AOG.ContinuousScale) =
    data

# TODO Rename stepintegral to something like hypervolume indicator (if that's
# what it is)
"""
    stepintegral(xs, ys)

Given X and Y coordinates, compute the integral of the corresponding step
function.

`ref` (a 2-tuple) is a lower bound/reference point.


## Example


```

julia> xs = [1,2,3,4,5];

julia> ys = [5,4,3,2,1];

julia> UnicodePlots.stairs(xs, ys)
     ┌────────────────────────────────────────┐
   5 │⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣇⣀⣀⣀⣀⣀⣀⣀⣀⣀⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠧⠤⠤⠤⠤⠤⠤⠤⠤⠤⡄⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠓⠒⠒⠒⠒⠒⠒⠒⠒⢲│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸│
     │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸│
   1 │⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸│
     └────────────────────────────────────────┘
     ⠀1⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀5⠀
julia> stepintegral(xs, ys)
19.0
julia> stepintegral(xs, ys; ref=(1,0)) # removes 5 volume units at the bottom
14.0
julia> stepintegral(xs, ys; ref=(0,1)) # removes 5 volume units at the left
14.0
julia> stepintegral(xs, ys; ref=(3,0)) # only considers volume right of x=3
5.0
julia> stepintegral(xs, ys; ref=(0,2)) # only considers volume above y=2
9.0
julia> stepintegral(xs, ys; ref=(3,2)) # only considers volume above y=2 and right of x=3
1.0
```
"""
function stepintegral(xs, ys; ref=(0, 0))
    # Sort.
    perm = sortperm(xs)
    xs = xs[perm]
    ys = ys[perm]

    # Add the volume from the reference point up to the first point in X
    # direction. If that volume is negative (i.e. the reference point's X value
    # is higher than the first point's X value), use 0.
    vol = clamp((xs[1] - ref[1]) * (ys[1] - ref[2]), 0, Inf)

    for idx in 1:(length(xs) - 1)
        # If the current X value is still smaller than the reference point's X
        # value, use the reference point's X value (`max`).
        #
        # If the value obtained in the first step is higher than the next X
        # value, use a width of 0 (i.e. don't do negative widths). Since `xs` is
        # sorted this only occurs if the reference point's X is greater than
        # both the current and the next X value.
        width = clamp(xs[idx + 1] - max(ref[1], xs[idx]), 0, Inf)

        # If the current Y value is smaller than the reference point, set the
        # height to 0.
        height = clamp(ys[idx] - ref[2], 0, Inf)

        vol += width * height
    end

    # Note that we do not add anything for the last point; this corresponds to a
    # falloff to the reference X coordinate (see above stair plot).

    return vol
end
