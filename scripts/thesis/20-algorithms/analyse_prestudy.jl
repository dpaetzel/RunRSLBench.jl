using Accessors
using Combinatorics
using Dates
using Dictionaries
using KittyTerminalImages
using LandscapeSimple
using LaTeXStrings
using Latexify
using ProgressMeter
using Serialization
using StatsBase
using TOML

using RunRSLBench.Plots
using RunRSLBench.HPO
using RunRSLBench.SupRB
using RunRSLBench.Utils
using RunRSLBench.Experiments

# I'm not sure any more why I needed these.
# include("configsuprb.jl")
include("_runprestudy.jl")

const dname = datadir("20-algorithms", "prestudy")
const dname_plots = plotsdir("analyse_prestudy")

function DrWatson._wsave(filename, fig::Figure, args...; kwargs...)
    return CairoMakie.save(filename, fig)
end

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    @warn "Reconsider to not serialize (this is not future proof!)"
    return serialize(filename, nt)
end

"""
Wrapper to be able to define `_wsave`.
"""
struct LaTeXTable
    df::DataFrame
end

function DrWatson._wsave(filename, tab::LaTeXTable, args...; kwargs...)
    return open(filename, "w") do io
        return println(io, latexify(string.(tab.df); env=:table))
    end
end

macro showall(arg)
    return quote
        show(stdout, "text/plain", $(esc(arg)))
    end
end

function compare_DT_runtimes()
    runs1 =
        searchruns(mlf, 41; filter="attributes.run_name LIKE \"734569\\_%\"")
    runs2 =
        searchruns(mlf, 41; filter="attributes.run_name LIKE \"734568\\_%\"")

    mlfruns = vcat(runs1, runs2)
    df = runs2df(mlfruns)

    # Fix types. Unlikely to yield strange things but always check, e.g. by
    # `show(stdout, "text/plain", describe(df))`!
    mapcols!(MLFlowUtils.parseth, df)

    layers =
        data(df) *
        mapping(
            "duration" => (d -> Dates.value(d) / 1000);
            color="params.variant",
            row="params.variant",
            # col="params.dgp.K" => AOG.nonnumeric,
        ) *
        AOG.histogram(; bins=50)
    layers2 =
        data(@by df ["params.variant"] begin
            :dmean = mean(Dates.value.(:duration)) / 1000
        end) *
        mapping(:dmean; color="params.variant") *
        visual(VLines)
    fig = draw(layers + layers2)
    display(fig)
    println(fig)

    return nothing
end

function analyse(; plots=true, reload=false, secondaryplots=false)
    urlmlf = if gethostname() == "anaxagoras" || gethostname() == "sokrates"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    (; mlfruns, df) = loadorfetchusable(mlf, "prestudy"; reload=reload)

    # Fix types. Unlikely to yield strange things but always check, e.g. by
    # `show(stdout, "text/plain", describe(df))`!
    mapcols!(MLFlowUtils.parseth, df)

    # Add variant column if it's not there (earlier code didn't have it).
    if "params.variant" ∉ names(df)
        @warn "Adding empty variant column because it's missing."
        df[!, "params.variant"] .= "unset"
    end

    # For more straightforward grids in AOG plots. Don't need it rn.
    df = add_dgpidx(df)
    _df = deepcopy(df)

    # Add a column for the mean over the holdouts and check whether that mean is
    # always over 2 values (1 train, 2 holdouts in the prestudy).
    #
    # Check whether the metrics.absolute_error.mean.* field for the seed used in
    # training is missing as expected.
    for row in eachrow(df)
        seedtrain = row.var"params.run.seedtrain"
        @assert ismissing(row["metrics.absolute_error.mean.$seedtrain"])
    end
    # Since the metrics.absolute_error.mean.* is missing (previous check), we
    # can simply (ab-)use skipmissing to get the sum over the holdout datasets.
    @rtransform! df $"metrics.absolute_error.mean.holdout_mean" = mean(
        skipmissing((values(
            AsTable(Cols(r"^metrics\.absolute_error\.mean\..*$")),
        ))),
    )

    # Add HPO objectives.
    df = @chain df begin
        @groupby Cols(r"^params\.dgp\..*", "params.run.seedtrain")
        combine(_) do sdf
            seedtrain = only(unique(sdf.var"params.run.seedtrain"))
            return addhpoobj!(sdf; seedtrain)
        end

        # Not sure where the missing in the type comes from (probably from doing
        # stuff with SubDataFrames).
        @transform! begin
            $"objective" = disallowmissing($"objective")
            $"metrics.absolute_error.mean.holdout_mean.scaled" =
                disallowmissing(
                    $"metrics.absolute_error.mean.holdout_mean.scaled",
                )
            $"metrics.nrules_incldefault.scaled" =
                disallowmissing($"metrics.nrules_incldefault.scaled")
        end
    end

    # Analyses.

    if confirm("Analyse HP ranges for being reasonable?")
        analyse_hplandscape(df)
    end

    if confirm("Analyse HPO stability if different dataset/another restart?")
        # Investigate how important restarts are for HPO. See [[Do I need to restart
        # for same dataset?]] and the docstrings of these steps.
        #
        # 1. Kendall's W over all configs (i.e. not just the best one).
        plot_kendalls_w(df, :restart)
        # 2. Count how often (across all datasets) the winning config changes due to
        # restarts for each alg variant.
        table_plot_best_config_stability(df, :restart)

        # Investigate how important multiple datasets are for HPO. See [[Do I need
        # to use multiple datasets per DGP?]] and the docstrings of these steps.
        #
        # 1. Kendall's W over all configs (i.e. not just the best one).
        plot_kendalls_w(df, :dataset)
        # 2. Count how often (across all datasets) the winning config changes due to
        # different datasets for each alg variant.
        table_plot_best_config_stability(df, :dataset)

        if confirm("Show HPO objective landscape overview?")
            # Show HPO objective landscape overview.
            for (alg, variant) in
                [("DT", "ae"), ("XCSF", "N400"), ("XCSF", "N800")]
                config_objective_overview(df, alg, variant)
                config_objective_overview(
                    df,
                    alg,
                    variant;
                    yaxis="metrics.nrules_incldefault",
                )
                config_objective_overview(
                    df,
                    alg,
                    variant;
                    yaxis="metrics.absolute_error.mean.holdout_mean",
                )
            end
        end
    end

    if confirm("Analyse best-config stability across DGPs at same grid point?")
        table_plot_best_config_stability_dgp(df)
    end

    if confirm("Analyse impact of #rules vs MAE on objective?")
        analyse_nrules_impact_on_objective(df)
    end

    if confirm("Analyse absolute error distributions?")
        foreach_ae_ecdf(df) do dfeval, dfdgp, DX, rcm, K
            # fixmetrics(mlf, dfeval)
            absolute_error_distributions(dfeval, dfdgp, DX, rcm, K)
            return nothing
        end
    end

    if false
        foreach_gridpoint(df) do dfgroup, DX, rcm, K, seedtrain
            paretofronts(dfgroup, DX, rcm, K, seedtrain)
            return nothing
        end

        printprogress(df)

        plotduration(df)
    end

    return nothing
end

"""
Add missing metrics (only required for prototype runs, later runs log this).
"""
function fixmetrics(mlf, dfeval)
    @chain dfeval begin
        @groupby [:run_id, :seedval]
        combine(_) do sdf
            seedval = only(unique(sdf.seedval))
            run_id = only(unique(sdf.run_id))
            return logmetric(
                mlf,
                run_id,
                "absolute_error.perc.50.$seedval",
                median(sdf.qabserr),
            )
        end
    end
    return nothing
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

function plotduration(df)
    set_mytheme!()

    # Plot duration distribution.
    fig = draw(
        data(df) *
        mapping("duration" => (x -> Dates.value(x) / 1000 / 60)) *
        mapping(; layout="params.algorithm") *
        AOG.histogram(; bins=30);
        axis=(;),
    )
    display(fig)
    safesave(
        plotsdir("analyse_rundton", savename("HistDuration", (;), "pdf")),
        fig,
    )
    println()

    display(
        draw(
            data(df) *
            visual(BoxPlot) *
            mapping(; layout="params.algorithm") *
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
    return nothing
end

function printprogress(df)
    # Print some progress stats.
    dgps_sel, git_dgps = prestudy_dgps()
    nrunsperconf = sum(dgps_sel.ndatasets .* dgps_sel.nreps)
    nruns = nrunsperconf * 2^m_prestudy
    @info "Analysing $(nrow(df)) / $nruns completed runs " *
          "(≈$(round(Int, nrow(df)/nruns*100))%)."
end

"""
Unified interface to load model and DGP AE ECDFs and apply a function to them,
grouped by `DX, rcm, K`.

Each row in the `df::DataFrame` corresponds to one run. For each run load all
the Absolute Error ECDFs (each approximated by min, 99 quantiles and max) of the
models created. Group these ECDFs by `DX, rcm, K`, load each DGP's and apply `f`
to each group (a long `DataFrame`) and its DGP ECDFs (another long `DataFrame`).
"""
function foreach_ae_ecdf(f, df)
    _df = df
    # df = @chain df begin
    #     @rsubset $"params.dgp.rate_coverage_min" == 0.8
    #     @rsubset $"params.dgp.DX" == 5 && $"params.dgp.K" == 1 ||
    #              $"params.dgp.DX" == 5 && $"params.dgp.K" == 20 ||
    #              $"params.dgp.DX" == 9 && $"params.dgp.K" == 20
    # end

    # There are two nested loops. The outer loop goes over DX, rcm and K (and
    # algorithms and variants but right now these are usually homogeneous) so
    # that we can group plots by that.
    groups = groupby(
        df,
        # Cols(Regex("params.dgp"), "params.algorithm", "params.variant"),
        [
            "params.dgp.DX",
            "params.dgp.rate_coverage_min",
            "params.dgp.K",
            "params.algorithm",
            "params.variant",
        ],
    )

    # While I could run `combine` on this I fear that this makes code much less
    # flexible because there is actually a lot of analysis happening per group.
    for key in keys(groups)
        @info "key=$key"
        DX = key.var"params.dgp.DX"
        rcm = key.var"params.dgp.rate_coverage_min"
        K = key.var"params.dgp.K"

        group = groups[key]
        @info "Group size (number of runs in the group): $(nrow(group))"

        # Long DataFrame collecting all the prediction data for all the algorithm
        # variants on all the DGPs with the current (DX, rcm, K).
        dfeval = DataFrame()
        dfdgp = DataFrame()

        # The inner loop goes over DGPs. per DGP taking part in the prestudy,
        # per algorithm and variant, 16 configs were run either once or repeated
        # 3 times on 3 different training datasets. Each row in each group
        # corresponds to one run.
        groups_dgp = groupby(group, Regex("params.dgp"))

        for key_dgp in keys(groups_dgp)
            group_dgp = groups_dgp[key_dgp]

            @info "Inner group size of DGP " *
                  "$(first(key_dgp.var"params.dgp.sha_condset", 8)): " *
                  "$(nrow(group_dgp))"

            # Since the DGP and training datasets are the same for all runs in this
            # group, can load it for any of the rows once.
            (; dgp, dgpmeta) = loadrundgp(group_dgp[1, :])
            datas = loadtrainingdata(dgp, dgpmeta)

            @showprogress for row in eachrow(group_dgp)
                df_train_pred = if gethostname() != "oc-compute03"
                    readarrowartifact(
                        "hoffmada@oc-compute03.informatik.uni-augsburg.de",
                        row.artifact_uri,
                        "df_train_pred.arrow",
                    )
                else
                    readarrowartifact(row.artifact_uri, "df_train_pred.arrow")
                end

                for col in names(df_train_pred)
                    seedval = parse(Int, Base.match(r"^seed_(.*)$", col)[1])

                    # Note that instead of run_id, sha_condset, seedtrain, idx_row,
                    # seedval we could keep those in a dict and only use a single number
                    # to map them. This would complicate things and I think I have
                    # enough RAM for these extra columns.

                    residuals_model = datas[seedval].y .- df_train_pred[:, col]
                    # Since I only need this for plotting rn I can as well only
                    # use as many points as required to plot sensibly.
                    #
                    # Note that the zeroth quantile is defined as the lowest
                    # datapoint (and the 100% one as the highest).
                    quant = LinRange(0, 1, 101)
                    qabserr = quantile(abs.(residuals_model), quant)

                    # Build a nice string summarizing the config of this
                    # particular run so we can group on it later on.
                    config = @chain DataFrame(row) begin
                        # Select all parameters that vary during HPO for this
                        # algorithm.
                        @select Cols(Regex("^params\\.alg\\.(?!fixed.*)"))
                        # Remove common "params.alg." prefix (11 characters).
                        rename(_) do x
                            return x[12:end]
                        end
                        only
                        pairs
                        join(["$k=$v" for (k, v) in _], ", ")
                    end

                    # Copy the data we have so far.
                    append!(
                        dfeval,
                        DataFrame(;
                            # Distinguish DGPs; `sha_condset` should be unique across
                            # DGPs.
                            sha_condset=key_dgp.var"params.dgp.sha_condset",
                            nrunsperconfig=nrow(group_dgp),
                            # Distinguish training sets; there may be multiple training
                            # sets per DGP.
                            seedtrain=row.var"params.run.seedtrain",
                            # Distinguish HP configs.
                            config,
                            # Plotting using this.
                            idxconfig=row.var"params.idxconfig",
                            # Keep run_id.
                            run_id=row.var"run_id",
                            # Distinguish repetitions (`run_id` could be used as well
                            # but I think `idx_rep` may facilitate some things).
                            idx_rep=row.var"params.run.idx_rep",
                            # Distinguish validation sets.
                            seedval,
                            # No need to be this verbose if we only care about residuals.
                            # idx_obs=1:(length(datas[seedval].y)),
                            # y=datas[seedval].y,
                            # y_pred_dgp=datas[seedval].y_pred_dgp,
                            # y_pred=df_train_pred[:, col],
                            # Add residuals.
                            # residuals_model=datas[seedval].y .- df_train_pred[:, col],
                            # Since I only need this for plotting rn I can as
                            # well only use as many points as required to plot
                            # sensibly.
                            quant,
                            qabserr,
                        ),
                    )
                end
            end

            dfdgp_ = DataFrame()
            for seedval in unique(dfeval.seedval)
                residuals_dgp = datas[seedval].y .- datas[seedval].y_pred_dgp
                quant = LinRange(0, 1, 101)
                qabserr = quantile(abs.(residuals_dgp), quant)
                append!(
                    dfdgp_,
                    DataFrame(;
                        sha_condset=key_dgp.var"params.dgp.sha_condset",
                        # Ugly that I have to add this here as well but
                        # otherwise grouping/layouting is difficult.
                        nrunsperconfig=nrow(group_dgp),
                        seedval,
                        quant,
                        qabserr,
                    ),
                )
            end
            append!(dfdgp, dfdgp_)
        end

        f(dfeval, dfdgp, DX, rcm, K)
    end
end

function absolute_error_distributions(dfeval, dfdgp, DX, rcm, K)
    set_mytheme!()

    # Check whether mean over :seedval is OK. For the purpose of plotting
    # “being OK” is defined as deviation from the mean is less than 1000th
    # of the data spread.
    for df in [dfeval, dfdgp]
        let df = @chain df begin
                @groupby Not(:seedval)
                @transform begin
                    :difftomean = abs.(:qabserr .- mean(:qabserr))
                end
            end
            @assert all(
                df.difftomean .<=
                0.001 * (maximum(df.qabserr) - minimum(df.qabserr)),
            )
        end
    end

    # Compute mean of :qabserr over :seedval.
    let dfeval = (@chain dfeval begin
            @groupby Not(:seedval, :qabserr)
            @combine begin
                :qabserr = mean(:qabserr)
            end
        end),
        dfdgp = (@chain dfdgp begin
            @groupby Not(:seedval, :qabserr)
            @combine begin
                :qabserr = mean(:qabserr)
            end
        end)

        # title = "$(prettyval(:DX)(DX))"
        fig = AOG.draw(
            AOG.mapping(;
                # Since :seedval does not introduce visual variance, we mean
                # over it (see above).
                # linestyle=:seedval => nonnumeric,
                layout=(:sha_condset, :nrunsperconfig) => (
                    (sha, nruns) ->
                        "DGP: $(first(sha, 6)),\nTotal Runs: $nruns"
                ),
            ) *
            AOG.mapping(
                :qabserr => "Absolute Error",
                :quant => "Cumulative Probability",
            ) *
            (
                AOG.data(dfeval) *
                # Color should be based on the HP config but start a new
                # line per run.
                # AOG.mapping(; color=:config, group=:run_id)
                AOG.mapping(; color=:idxconfig, group=:run_id) +
                # Add ECDF of DGP's Absolute Error.
                AOG.data(dfdgp) * AOG.visual(; color=:black)
            ) *
            AOG.visual(Lines);
            facet=(; linkxaxes=:none, linkyaxes=:none),
            legend=(; show=false),
            figure=(;),
        )
        display(fig)
        println()

        safesave(
            plotsdir(
                "analyse_prestudy",
                savename("AEECDF", (; DX, rcm, K), "pdf"),
            ),
            fig,
        )
    end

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

"""
Applies `f` to each `DX, rcm, K` group in `df::DataFrame` after some
preprocessing.

Preprocessing includes:
- Ensuring that the same number of runs per DGP is considered by
  - Selecting only runs using the first training dataset (hardcoded rn)
  - Selecting only runs of the first repetition (hardcoded rn)
- Collapsing evaluation metrics (currently just median) on several evaluation
  datasets to their mean (make sure that you check whether this is sensible by
  running `absolute_error_distributions` which checks whether means are close
  together).

Other than `foreach_ae_ecdf`, does not load and concatenate all the AE data from
disk but only works with what is directly in the MLflow logs.
"""
function foreach_gridpoint(f, df; seedtrain=100)
    _df = df

    # This loop goes over DX, rcm and K (and algorithms and variants but right
    # now these are usually homogeneous) so that we can group plots by that.
    groups = groupby(
        df,
        # Cols(Regex("params.dgp"), "params.algorithm", "params.variant"),
        [
            "params.dgp.DX",
            "params.dgp.rate_coverage_min",
            "params.dgp.K",
            "params.algorithm",
            "params.variant",
        ],
    )

    # While I could run `combine` on this I fear that this makes code much less
    # flexible because there is actually a lot of analysis happening per group.
    for key in keys(groups)
        @info "key=$key"
        DX = key.var"params.dgp.DX"
        rcm = key.var"params.dgp.rate_coverage_min"
        K = key.var"params.dgp.K"

        group = groups[key]
        @info "Group size (number of runs in the group): $(nrow(group))"

        let group = @chain group begin
                # Filter to have equally many evals per DGP.
                @rsubset $"params.run.seedtrain" == seedtrain
                @rsubset $"params.run.idx_rep" == 1

                @aside @assert !isempty(_) "Empty DataFrame after restricting " *
                                           "to seedtrain=100 and idx_rep=1"

                # Since we only kept `seedtrain==100` this columns is all `missing`
                # (evaluation on training data is written to another column if at
                # all).
                @select Not("metrics.absolute_error.perc.50.100")

                # Stack the (two) eval columns (one column per eval seed).
                stack(
                    _,
                    r"metrics\.absolute_error\.perc\.50\..*";
                    variable_name="seedval",
                    value_name="metrics.absolute_error.perc.50",
                )

                # Parse eval seeds to `Int`s.
                @rtransform :seedval = parse(
                    Int,
                    Base.match(
                        r"metrics\.absolute_error\.perc\.50\.(.*)",
                        :seedval,
                    )[1],
                )

                @groupby Not(:seedval, "metrics.absolute_error.perc.50")

                # Per one training dataset and repetition (training data seed and
                # repetition index selected a few lines earlier), there are now two
                # evals expected (i.e. two rows).
                @aside combine(_) do sdf
                    @assert nrow(sdf) == 2 "$(nrow(sdf))"
                end
                # Keep this around in case I need to debug what causes additional
                # rows.
                # combine(_) do sdf
                #     return filter(
                #         x -> length(x[2]) > 1,
                #         names(sdf) .=> unique.(eachcol(sdf)),
                #     )
                # end

                @combine begin
                    $"metrics.absolute_error.perc.50" =
                        mean($"metrics.absolute_error.perc.50")
                end
            end
            f(group, DX, rcm, K, seedtrain)
        end
    end

    return nothing
end

function paretofronts(dfgroup, DX, rcm, K, seedtrain)
    @warn "This is incomplete so far and probably unneeded"
    fig = draw(
        AOG.data(dfgroup) *
        AOG.mapping(;
            # Since :seedval does not introduce visual variance, we mean
            # over it (see above).
            # linestyle=:seedval => nonnumeric,
            layout="params.dgp.sha_condset" =>
                sha -> "DGP: $(first(sha, 6))",
        ) *
        # AOG.mapping(; color="params.idxconfig") *
        AOG.mapping(
            "metrics.nrules_incldefault",
            "metrics.absolute_error.perc.50",
        ) *
        visual(ParetoFront; xjitterfactor=0.01);
        axis=(;),
    )
    safesave(
        plotsdir(
            "analyse_prestudy",
            savename("ParetoFronts", (; DX, rcm, K), "pdf"),
        ),
        fig,
    )

    Main.@infiltrate
    error("Infiltrated")

    return nothing
end

function addhpoobj!(sdf; seedtrain)
    dgpmeta = @chain sdf begin
        @select Cols(r"^params\.dgp\..*")
        rename(_) do x
            return x[12:end]
        end
        # Check whether the DataFrame really only contains data about a single
        # DGP (and whether it's thus really OK to only take the first row).
        @aside @assert all(length.(unique.(eachcol(_))) .== 1)
        first
    end

    _fobj, obj_max = HPO.objective(dgpmeta, seedtrain)

    # Rename the fields returned by _fobj to follow the convention.
    function fobj(mae, Kp1)
        (obj, mae_scaled, Kp1_scaled) = _fobj(mae, Kp1)
        return (;
            objective=obj,
            var"metrics.absolute_error.mean.holdout_mean.scaled"=mae_scaled,
            var"metrics.nrules_incldefault.scaled"=Kp1_scaled,
        )
    end

    # May be helpful to have this available (e.g. for plotting).
    @rtransform! sdf :objective_max = obj_max
    @transform! sdf $AsTable = DataFrame(
        fobj.(
            $"metrics.absolute_error.mean.holdout_mean",
            $"metrics.nrules_incldefault",
        ),
    )

    return sdf
end

"""
For that alg and variant: For each (DGP, repetition, training dataset) (one
line connecting the dots) plot obj values of all configs.

See [[Config-objective overview plots]].
"""
function config_objective_overview(df, alg, variant; yaxis="objective")
    fig = draw(
        AOG.data(
            @chain df begin
                @rsubset $"params.algorithm" == alg
                @rsubset $"params.variant" == variant
                @orderby $"params.idxconfig"
                @rtransform $"group" = (
                    $"params.dgp.sha_condset",
                    $"params.dgp.seeddgp",
                    $"params.run.idx_rep",
                    $"params.run.seedtrain",
                )
            end
        ) *
        mapping(;
            col="params.dgp.DX" => AOG.nonnumeric,
            row="params.dgp.K" => AOG.nonnumeric,
        ) *
        mapping(;
            color="params.dgp.seeddgp" => nonnumeric,
            group="group" => nonnumeric,
        ) *
        (
            mapping("params.idxconfig", yaxis) * visual(ScatterLines)
            # +
            # mapping("objective_max" => (x -> x * (1 + 0.2rand()))) *
            # visual(HLines)
        );
        facet=(; linkyaxes=:none,),
        legend=(; show=false),
    )
    display(fig)
    println()

    return nothing
end

"""
Plot `yaxis` as barplots grouped by grid point etc.
"""
function plot_cors(
    df,
    yaxis;
    algorithm,
    variant,
    grp_idx_rep=true,
    grp_seedtrain=true,
)
    let df = @chain df begin
            # Irrelevant b/c I filtered earlier but I'm leaving it in for future
            # safety (i.e. in case I move this function).
            @aside if "params.algorithm" ∈ names(_) || "params.variant" ∈ names(_)
                error(
                    "df should be filtered by params.algorithm and " *
                    "params.variant but isn't",
                )
            end
        end
        fig = draw(
            AOG.data(
                # Ugly af but I don't know rn how get the options of grp_idx_rep
                # and grp_seedtrain into this otherwise.
                @rtransform df $"group" = tuple(
                    AsTable(
                        vcat(
                            ["params.dgp.sha_condset", "params.dgp.seeddgp"],
                            grp_idx_rep ? ["params.run.idx_rep"] : [],
                            grp_seedtrain ? ["params.run.seedtrain"] : [],
                        ),
                    ),
                )
            ) *
            mapping(;
                col="params.dgp.DX" => AOG.nonnumeric,
                row="params.dgp.K" => AOG.nonnumeric,
            ) *
            mapping(;
                color="params.dgp.seeddgp" => nonnumeric,
                group="group" => nonnumeric,
            ) *
            (mapping("group" => identity => "", yaxis) * visual(BarPlot));
            axis=(; xticklabelsvisible=false),
            figure=(; title="$yaxis of $algorithm $variant"),
            facet=(; linkyaxes=:none),
            legend=(; show=false),
        )
        display(fig)
        println()
        return nothing
    end
end

"""
Check whether ordering of nrules_incldefault is actually always the same as
ordering of the objective (by computing Kendall's τ to check similarity of
ordering).

Do the same for MAE.

Further, look at ranges of scaled MAE and nrules values.
"""
function analyse_nrules_impact_on_objective(df)
    # Looping simplifies the code enourmously.
    for alg in unique(df.var"params.algorithm")
        df_ = @rsubset df $"params.algorithm" == alg
        for variant in unique(df_.var"params.variant")
            @show alg variant
            let df = @chain df begin
                    # This is very important as otherwise Kendall's τ etc. don't
                    # make sense at all.
                    @orderby $"params.idxconfig"
                    @rsubset $"params.variant" == variant
                    @groupby [
                        # Keep these.
                        "params.dgp.DX",
                        "params.dgp.K",
                        "params.dgp.rate_coverage_min",
                        # Group by these.
                        "params.dgp.sha_condset",
                        "params.dgp.seeddgp",
                        "params.run.idx_rep",
                        "params.run.seedtrain",
                    ]
                    # <= instead of == because some runs may be still running.
                    @aside @assert all(combine(_, nrow).nrow .<= 16)
                    @aside @assert all(combine(_, nrow).nrow .> 0)
                    @combine begin
                        $"ρ_nrules_mae" = cor(
                            $"metrics.nrules_incldefault.scaled",
                            $"metrics.absolute_error.mean.holdout_mean.scaled",
                        )
                        $"τ_nrules_mae" = corkendall(
                            $"metrics.nrules_incldefault.scaled",
                            $"metrics.absolute_error.mean.holdout_mean.scaled",
                        )
                        $"τ_objective_mae" = corkendall(
                            $"objective",
                            $"metrics.absolute_error.mean.holdout_mean.scaled",
                        )
                        $"τ_objective_nrules" = corkendall(
                            $"objective",
                            $"metrics.nrules_incldefault.scaled",
                        )
                        $"metrics.nrules_incldefault.scaled.min" =
                            minimum($"metrics.nrules_incldefault.scaled")
                        $"metrics.nrules_incldefault.scaled.max" =
                            maximum($"metrics.nrules_incldefault.scaled")
                        $"metrics.nrules_incldefault.scaled.range" =
                            maximum($"metrics.nrules_incldefault.scaled") -
                            minimum($"metrics.nrules_incldefault.scaled")
                        $"metrics.absolute_error.mean.holdout_mean.scaled.min" =
                            minimum(
                                $"metrics.absolute_error.mean.holdout_mean.scaled",
                            )
                        $"metrics.absolute_error.mean.holdout_mean.scaled.max" =
                            maximum(
                                $"metrics.absolute_error.mean.holdout_mean.scaled",
                            )
                        $"metrics.absolute_error.mean.holdout_mean.scaled.range" =
                            maximum(
                                $"metrics.absolute_error.mean.holdout_mean.scaled",
                            ) - minimum(
                                $"metrics.absolute_error.mean.holdout_mean.scaled",
                            )
                    end
                end
                plot_cors(df, "τ_objective_nrules"; algorithm=alg, variant)
                plot_cors(df, "τ_nrules_mae"; algorithm=alg, variant)
                plot_cors(df, "τ_objective_mae"; algorithm=alg, variant)
                plot_cors(df, "ρ_nrules_mae"; algorithm=alg, variant)
                @show alg variant
                @showall select(df, r"τ.*", r"ρ.*")
                println()
                @show alg variant
                @showall select(
                    df,
                    "metrics.absolute_error.mean.holdout_mean.scaled.min" => "mmae_min",
                    "metrics.absolute_error.mean.holdout_mean.scaled.max" => "mmae_max",
                    "metrics.nrules_incldefault.scaled.min" => "nrules_min",
                    "metrics.nrules_incldefault.scaled.max" => "nrules_max",
                    "metrics.nrules_incldefault.scaled.range" => "nrules_range",
                    "metrics.absolute_error.mean.holdout_mean.scaled.range" => "mmae_range",
                )
                println()
            end
        end
    end
end

"""
For each algorithm × variant, compute for each DGP × training dataset Kendall's
W of the config orderings of the different restarts. Then, plot those W values
in a grid of DX × K and also as a ECDF (from which we can read off how many of
the τs are above a value like 0.8).
"""
function config_order_correlation_over(df, overwhat)
    if overwhat ∉ [:dataset, :restart]
        error("overwhat=$overwhat not supported")
    end

    coloverwhat =
        overwhat == :restart ? "params.run.idx_rep" : "params.run.seedtrain"
    notcoloverwhat =
        overwhat == :restart ? "params.run.seedtrain" : "params.run.idx_rep"
    ncol =
        overwhat == :restart ? "params.study.nreps" : "params.study.ndatasets"

    let df = @chain df begin
            # Very important as otherwise Kendall's W etc. don't make
            # sense.
            @orderby $"params.idxconfig"
            # In particular, do NOT group by `coloverwhat`.
            @groupby [
                # Group by these for now as well (and later aggregate for each
                # of them).
                "params.algorithm",
                "params.variant",
                # Keep these.
                "params.dgp.DX",
                "params.dgp.K",
                "params.dgp.rate_coverage_min",
                "params.study.ndatasets",
                "params.study.nreps",
                # Group by these.
                "params.dgp.sha_condset",
                "params.dgp.seeddgp",
                notcoloverwhat,
            ]
            @aside @assert all(combine(_, nrow).nrow .> 0)
            combine(_) do sdf
                sdf = @chain sdf begin
                    @select begin
                        $"params.idxconfig"
                        $coloverwhat
                        :objective
                    end
                    disallowmissing
                end
                # Transform the DataFrame such that there is one column
                # per value of `coloverwhat` (and one column for
                # `"params.idxconfig"`).
                sdf = unstack(sdf, coloverwhat, :objective)
                # Just to be sure.
                sdf = disallowmissing(sdf)
                # Not sure how important this really is here but let's
                # rather be sure (I think object ordering may not matter
                # as long as it is consistent across judges?).
                sdf = @orderby sdf $"params.idxconfig"
                mat = Matrix(@select sdf Not("params.idxconfig"))
                return (; kendalls_w=Utils.kendalls_w(mat))
            end
        end

        # Sanity check.
        # @chain df begin
        #     @groupby ["params.algorithm", "params.variant"]
        #     @combine :nrow = length(:kendalls_w)
        # end

        # Sanity checks help everyone.
        if any(ismissing.(df.kendalls_w))
            @warn "Some Kendall's W returned missing unexpectedly, " *
                  "should investigate"
        end

        if any(isnan.(skipmissing(df.kendalls_w)))
            @warn "There are " *
                  "$(count(isnan, skipmissing(df.kendalls_w))) NaNs " *
                  "in the Kendall's W values (presumably due to " *
                  "all-objective-values-equal for some DGPs)"
        end

        return df
    end
end

"""
If `changedbywhat=:dataset`, then swap dataset and restart in this description.

Also check the docstring of `best_config_changed_by_dgp` which uses a similar
analysis.

For each algorithm × variant, compute for each DGP × training dataset how often
a restart results in a different best config. This is done by looking at all
pairs of restarts (3 pairs if 3 restarts) and counting how many of of those
pairs have the same best config (and then computing the inverse by using the
total number of pairs).

This gives us one rate per DGP × training dataset. Those rates can be plotted as
an ECDF (to see what percentage of rates is below a certain value).

We can also pool over DGP × training dataset and compute a total rate for this
algorithm variant (which may be seen as an estimate of the probability that
restarts change the best config).

Note that for 3 runs this can only be 0, 2/3, or 1 (never 1/3).
- 0: unanimous winner (stable).
- 2/3: one run disagrees (2–1 split).
- 1: all three runs pick different winners (chaotic).
"""
function best_config_changed_by(df, changedbywhat)
    if changedbywhat ∉ [:dataset, :restart]
        error("changedbywhat=$changedbywhat not supported")
    end

    # These definitions are ugly but I first wrote this code hardcoding
    # everything for looking at variance from nreps and then retrofitted support
    # of :dataset.
    colsubset =
        changedbywhat == :restart ? "params.study.nreps" :
        "params.study.ndatasets"
    # These are required because we want to group (or not) by seedtrain or
    # idx_rep depending on whether changedbywhat=:dataset or
    # changedbywhat=:restart.
    colchangedby =
        changedbywhat == :restart ? "params.run.idx_rep" :
        "params.run.seedtrain"
    colnotchangedby =
        changedbywhat == :restart ? "params.run.seedtrain" :
        "params.run.idx_rep"

    return @chain df begin
        @rsubset $colsubset > 1
        # Very important as otherwise Kendall's τ etc. don't make
        # sense.
        @orderby $"params.idxconfig"
        @groupby [
            "params.algorithm",
            "params.variant",
            # Keep these.
            "params.dgp.DX",
            "params.dgp.K",
            "params.dgp.rate_coverage_min",
            "params.study.ndatasets",
            "params.study.nreps",
            # Group by these.
            "params.dgp.sha_condset",
            "params.dgp.seeddgp",
            colnotchangedby,
            # DO in the first pass group by "colchangedby" to
            # compute the best config for this.
            colchangedby,
        ]
        @aside @assert all(combine(_, nrow).nrow .> 0)
        @combine $"idxconfig.best" = $"params.idxconfig"[argmin($"objective")]
        # 2nd pass: Do not group by colchangedby now.
        @groupby [
            "params.algorithm",
            "params.variant",
            # Keep these.
            "params.dgp.DX",
            "params.dgp.K",
            "params.dgp.rate_coverage_min",
            "params.study.ndatasets",
            "params.study.nreps",
            # Group by these.
            "params.dgp.sha_condset",
            "params.dgp.seeddgp",
            colnotchangedby,
        ]
        # DataFrameMeta's @astable makes it possible that
        # intermediate results can be used within the same begin…end
        # block.
        @combine @astable begin
            # Some runs may still be missing, let's be sure. Note
            # that this does not do extensive checking (but only
            # checks cases where at least one run exists), use
            # checkprestudy.jl for more extensive checking.
            $"nruns_actual" = length($colchangedby)
            # Maximum number of pairwise comparisons for this number of
            # restarts.
            $"npairs_total" = binomial.($"nruns_actual", 2)
            # Count how often each config was the best.
            $"counts_idxconfig_best" = countmap($"idxconfig.best")
            $"npairs_same_winner" =
                sum(binomial.(values($"counts_idxconfig_best"), 2))
            $"npairs_different_winner" =
                $"npairs_total" .- $"npairs_same_winner"
            $"rate_different_winner" =
                $"npairs_different_winner" ./ $"npairs_total"
        end
        # Sanity check.
        @transform $"nruns_lt_nrunsconfigured" = $"nruns_actual" .< $colsubset
        @aside begin
            @warn "Ignoring " *
                  string(count(<(2), _.nruns_actual)) *
                  " of " *
                  string(length(_.nruns_actual)) *
                  " DGP-$colnotchangedby combinations with less " *
                  "than " *
                  "2 repetitions. Presumably b/c that's how they " *
                  "were defined in the prestudy_dgps or because " *
                  "runs are still unfinished.\n" *
                  string(count(_.nruns_lt_nrunsconfigured)) *
                  " are suspicious (i.e. less than the configured " *
                  "number of reps), use checkprestudy.jl to check."
        end

        # Sanity check! Note that the nice DataFramesMeta access pattern
        # isn't allowed within @aside @assert apparently.
        @aside @assert all(_[:, :nruns_actual] .<= _[:, colsubset])

        # Some of the next steps assume that there were exactly 3
        # repetitions (or datasets if changedbywhat=:datasets). If there
        # were more or less, the hardcoded fractions (unanimous, 2to1,
        # 1to1to1) need to be changed and there may be more than 3 cases to
        # consider.
        @aside @assert all(_[:, colsubset] .== 3)

        # Note that `@astable` is like Haskell's `rec` and allows access of
        # just-created fields.
        @by ["params.algorithm", "params.variant"] @astable begin
            # A rough estimate of the probability that if this algorithm
            # variant is repeated/run on a different dataset (with this many
            # configs etc.), a different winner comes out.
            :rate_different_winner_pooled =
                sum(:npairs_different_winner) / sum(:npairs_total)

            # Since pooling hides heterogeneity across tasks, also note down
            # these.
            :median_rate_different_winner = median(:rate_different_winner)
            :iqrl_rate_different_winner =
                quantile(:rate_different_winner, 0.25)
            :iqru_rate_different_winner =
                quantile(:rate_different_winner, 0.75)

            # There are only 3 possible outcomes for 3 runs: 0.0
            # (unanimous), 2/3 (one rep disagrees), 1 (all reps disagree).
            :cm = countmap(:rate_different_winner)
            # Any column is fine to obtain the length of this group as long
            # (as the column was created before the @by).
            :ntasks = length(:npairs_different_winner)
            :rate_tasks_unanimous = get(:cm, 0.0, 0) / :ntasks
            :rate_tasks_2to1 = get(:cm, 2 / 3, 0) / :ntasks
            :rate_tasks_1to1to1 = get(:cm, 1.0, 0) / :ntasks
        end
    end
end

function plot_kendalls_w(df, overwhat)
    set_mytheme!()

    if overwhat == :restart
        xlabel = "Kendall's W of configuration rankings across restarts"
        ylabel = "Fraction of Datasets"
    else
        @warn "Improve xlabel, say “datasets sampled from the same DGP”?"
        xlabel = "Kendall's W of configuration rankings across datasets"
        ylabel = "Fraction of DGPs and Restarts"
    end
    dfw = config_order_correlation_over(df, overwhat)
    # ECDF (across all DGPs and datasets) of Kendall's W values achieved
    # for config orderings from different $(string(overwhat))s (i.e. only
    # considering cases where multiple $(string(overwhat))s were performed).
    for bygridpoint in [true, false]
        layout = if bygridpoint
            (;
                layout=("params.dgp.DX", "params.dgp.K") => (
                    (DX, K) -> LaTeXString(
                        "$(prettyval(:DX)(DX)), $(prettyval(:K)(K))",
                    )
                )
            )
        else
            (;)
        end

        layers =
            AOG.data(
                @chain dfw begin
                    @rsubset !ismissing(:kendalls_w)
                    # ECDFPlot needs all to be not NaN.
                    @rtransform :kendalls_w =
                        isnan(:kendalls_w) ? 1.1 : (:kendalls_w)
                end
            ) *
            AOG.mapping(
                :kendalls_w => xlabel;
                color=("params.algorithm", "params.variant") =>
                    ((a, v) -> "$a ($v)"),
                linestyle="params.algorithm" => "Algorithm",
                layout...,
            ) *
            visual(ECDFPlot)
        fig = draw(layers; axis=(; ylabel))

        fpath = savename(
            dname_plots * "/ECDFKendallsW",
            (; overwhat, bygridpoint),
            "pdf",
        )
        safesave(fpath, fig)
        @info "Stored Kendall's W ECDF plot in $fpath ."

        display(fig)
        println()
    end
end

function table_plot_best_config_stability(df, changedbywhat)
    set_mytheme!()

    dfrates = best_config_changed_by(df, changedbywhat)

    # Drop this, no need to keep it.
    @select! dfrates Not(:cm)

    let dfrates_stacked = stack(
            dfrates,
            [:rate_tasks_unanimous, :rate_tasks_2to1, :rate_tasks_1to1to1],
        )
        @rtransform! dfrates_stacked :Agreement = replace(
            :variable,
            "rate_tasks_" => "",
            "unanimous" => "Unanimous",
            "2to1" => "2:1",
            "1to1to1" => "1:1:1",
        )
        layers =
            AOG.data(dfrates_stacked) *
            mapping(
                ("params.algorithm", "params.variant") =>
                    ((a, v) -> "$a ($v)") => "Algorithm Variant",
                :value => "Rate";
                color=:Agreement,
                stack=:Agreement,
            ) *
            visual(BarPlot)
        fig = draw(layers; axis=(; xticklabelrotation=pi / 4))

        fpath = savename(
            dname_plots * "/BarPlotBestConfigAgreementRates",
            (; changedbywhat),
            "pdf",
        )
        safesave(fpath, fig)
        @info "Stored agreement rates barplot in $fpath ."

        display(fig)
        println()
    end

    mapcols!(
        dfrates;
        cols=Not("params.algorithm", "params.variant", "ntasks"),
    ) do v
        return round.(v .* 100; digits=1)
    end
    @info "Changes to the winning config due to different " *
          "$(string(changedbywhat))"

    fpath = savename(
        dname_plots * "/BestConfigStabilityLong",
        (; changedbywhat),
        "tex",
    )
    safesave(fpath, LaTeXTable(dfrates))
    @info "Stored verbose stability estimates of best config in $fpath ."

    @chain dfrates begin
        @select! Not(r"^rate_tasks_.*")
        @rename! begin
            $"Algorithm" = $"params.algorithm"
            $"Variant" = $"params.variant"
            $"#Tasks considered" = $"ntasks"
        end
        @select! begin
            $"Algorithm"
            $"Variant"
            $"#Tasks considered"
            $"rate_different_winner_pooled"
            $"median_rate_different_winner"
            $"iqrl_rate_different_winner"
            $"iqru_rate_different_winner"
        end
    end

    fpath = savename(
        dname_plots * "/BestConfigStability",
        (; changedbywhat),
        "tex",
    )
    safesave(fpath, LaTeXTable(dfrates))
    @info "Stored stability estimates of best config in $fpath ."

    println("dfrates:")
    println(dfrates)
    println()

    return nothing
end

function hpvarynames(alg, variant)
    return collect(
        propertynames(hpsvary(modeltype(alg), variant, (;), 1, 1).hps_vary),
    )
end

"""
Compute for a rank the distance (in ranks) to the closest minimum/maximum ranks
and then normalize to [0, 1] where 1 means “rank is exactly in the centre” (only
achievable for odd `n`) and 0 means “rank is at an edge”.

If top performers were unrelated to the parameter, the expected value of this is
about 0.47:
```
julia> mean([edgescore(r, 16) for r in sample(1:16, 100000)])
0.4650026666666668
````
"""
@inline function edgescore(rank, n)
    Δedge = min(rank - 1, n - rank)
    # Normalize to [0, 1]. 1 means dead centre, 0 means at an edge.
    return Δedge * 2 / (n - 1)
end

"""
Return start and end of the central `k` indices of a collection of length `n`.

For some combinations of `k` and `n` odd or even, then is one more index on the
upper side of the central `k` ones. (Does not matter in the present code because
where this is used, there is symmetry.)
"""
@inline function centralidxs(n, k)
    # There are `n - k` indices on either side of the center.
    lo = floor(Int, (n - k) / 2) + 1
    hi = lo + k - 1
    return lo, hi
end

function analyse_hplandscape(df)
    set_mytheme!()

    for alg in unique(df.var"params.algorithm")
        df_ = @rsubset df $"params.algorithm" == alg
        for variant in unique(df_.var"params.variant")
            @show alg variant

            hps = hpvarynames(alg, variant)
            hps = "params.alg." .* string.(hps)
            hps_ = intersect(string.(propertynames(df)), hps)
            if union(hps, hps_) != hps_
                @warn "Some hyperparameters, $(setdiff(hps, hps_)), are " *
                      "not in MLflow but in hpvarynames!"
            end
            hps = hps_

            dfhps = @chain df begin
                @rsubset $"params.algorithm" == alg
                @rsubset $"params.variant" == variant
                @aside @warn "Since prelim data looks like that's OK, " *
                             "only considering the first dataset here!"
                @rsubset $"params.run.seedtrain" == 100
                # Summarize objective values across reps by *not* grouping by
                # `"params.run.idx_rep"`.
                @groupby Cols([
                    "params.dgp.DX",
                    "params.dgp.K",
                    "params.dgp.rate_coverage_min",
                    "params.dgp.sha_condset",
                    "params.dgp.seeddgp",
                    "idx_dgp",
                    "params.idxconfig",
                    hps...,
                ])
                @combine begin
                    :objective_mean = mean(:objective)
                    :objective_median = median(:objective)
                end
            end

            dfhprangecheck = @chain dfhps begin
                @groupby [
                    "params.dgp.DX",
                    "params.dgp.K",
                    "params.dgp.rate_coverage_min",
                    "params.dgp.sha_condset",
                    "params.dgp.seeddgp",
                    "idx_dgp",
                ]
                # Get the top 25% of configs.
                combine(_) do sdf
                    nconfs = length(sdf.objective_mean)
                    nbest = ceil(Int, 0.25 * nconfs)

                    # Compute a rank for each config.
                    # perm = sortperm(sdf.objective_mean; rev=true)
                    # ranks = (1:nconfs)[perm]

                    # Compute indices of the top configs.
                    idxs_top025 = sortperm(
                        sdf.objective_mean;
                        alg=PartialQuickSort(1:nbest),
                    )[1:nbest]

                    # For reference, some best and worst cases.
                    if isodd(nbest)
                        error(
                            "not 100% sure whether this code works for odd nbest",
                        )
                    end
                    # First worst case is if the top configs are kinda equally split at
                    # the lower and upper bounds.
                    worstcase1 = [
                        (1:(nbest / 2))...,
                        ((nconfs - (nbest / 2) + 1):nconfs)...,
                    ]
                    # Second worst case is if the top configs are all at the lower (or
                    # upper, this is symmetric) bound.
                    worstcase2 = 1:nbest
                    edgescores_mean_min_theo1 =
                        mean(edgescore.(worstcase1, nconfs))
                    edgescores_mean_min_theo2 =
                        mean(edgescore.(worstcase2, nconfs))
                    edgescores_median_min_theo1 =
                        median(edgescore.(worstcase1, nconfs))
                    edgescores_median_min_theo2 =
                        median(edgescore.(worstcase2, nconfs))

                    # Best case is if the top configs are as central as they get.
                    bestcase =
                        let (lopt, uopt) = centralidxs(nconfs, nbest)
                            lopt:uopt
                        end
                    edgescores_mean_max_theo =
                        mean(edgescore.(bestcase, nconfs))
                    edgescores_median_max_theo =
                        median(edgescore.(bestcase, nconfs))

                    # Compute a simple correlation and edge rank sentinel for each parameter
                    ncheck = 2
                    rankslow, rankshigh =
                        1:ncheck, ((nconfs - ncheck + 1):nconfs)
                    thresh_spearman = 0.4

                    dfout = @chain DataFrame(; param=hps) begin
                        @rtransform @astable begin
                            :edgescores_mean_min_theo1 =
                                edgescores_mean_min_theo1
                            :edgescores_mean_min_theo2 =
                                edgescores_mean_min_theo2
                            :edgescores_mean_max_theo =
                                edgescores_mean_max_theo

                            :edgescores_median_min_theo1 =
                                edgescores_median_min_theo1
                            :edgescores_median_min_theo2 =
                                edgescores_median_min_theo2
                            :edgescores_median_max_theo =
                                edgescores_median_max_theo

                            # Compute ranks for all configs wrt to the current
                            # param (`:param` is macro-ed to the param value in
                            # the current row in `dfout`).
                            :ranks = ordinalrank(sdf[:, :param])

                            # Compute edge scores of the ranks (of the current
                            # param) of the top configs (top wrt objective).
                            :ranks_top025 = :ranks[idxs_top025]
                            :edgescores_all =
                                edgescore.(:ranks_top025, nconfs)

                            # Summarize edge scores.
                            :edgescores_mean = mean(:edgescores_all)
                            :edgescores_median = median(:edgescores_all)
                            :edgescores_min = minimum(:edgescores_all)

                            # Compute Spearman's correlation between the current param
                            # (`:param` is macro-ed to the param value in the
                            # current row in `dfout`) and the objective.
                            :corspearmans = corspearman(
                                parse.(
                                    Float64,
                                    disallowmissing(sdf[:, :param]),
                                ),
                                sdf.objective_mean,
                            )

                            :lboundhugged =
                                any(rankslow .∈ Ref(:ranks_top025))
                            :uboundhugged =
                                any(rankshigh .∈ Ref(:ranks_top025))

                            # Lowest rank is given to the lowest value:
                            # `ordinalrank(1:10) == 1:10`.
                            #
                            # If Spearman's is positive, then objective
                            # increases as :param increases. Since lower
                            # objective values are better, we have to check
                            # whether there is edge hugging at the low end.
                            :lboundsentinelfires =
                                :corspearmans >= thresh_spearman &&
                                :lboundhugged
                            # If Spearman's is negative, then objective
                            # decreases as :param increases. Since lower
                            # objective values are better, we have to check
                            # whether there is edge hugging at the high end.
                            :uboundsentinelfires =
                                :corspearmans <= -thresh_spearman &&
                                :uboundhugged
                        end
                        @select Not(:ranks)
                    end

                    return dfout
                end

                # This allows to order below barplots by edge scores.
                @groupby [:param]
                @transform :rank_edgescores_mean =
                    ordinalrank(:edgescores_mean)

                # Create labels for plotting.
                @rtransform :fires =
                # TODO Rename these, they are not measuring whether at the end
                # but at the end AND Spearman's.
                    if :lboundsentinelfires && :uboundsentinelfires
                        "Both"
                    elseif :lboundsentinelfires
                        "Lower Bound"
                    elseif :uboundsentinelfires
                        "Upper Bound"
                    else
                        "Neither"
                    end
                # TODO Use this to signal possible problems
                @rtransform :islow_edgescores_mean =
                    :edgescores_mean <= 0.3
            end

            if confirm("Plot mean edge scores per grid point?")
                layers =
                    mapping(;
                        row=(
                            "params.dgp.DX",
                            "params.dgp.K",
                            "params.dgp.rate_coverage_min",
                        ) => (
                            (DX, K, rcm) -> LaTeXString(
                                "$(prettyval(:DX)(DX)), $(prettyval(:K)(K)), " *
                                "$(prettyval(:rate_coverage_min)(rcm))",
                            )
                        ),
                        # col="params.dgp.DX" => AOG.nonnumeric,
                        # row="params.dgp.K" => AOG.nonnumeric,
                    ) *
                    data(@chain dfhprangecheck begin
                        # @rsubset $"params.dgp.rate_coverage_min" == 0.8
                    end) *
                    (
                        (
                            mapping(
                                "param" =>
                                    presorted ∘
                                    (x -> replace(x, r"^params.alg." => "")),
                            ) *
                            mapping(
                                "edgescores_mean";
                                color=:idx_dgp => nonnumeric,
                            ) *
                            visual(BarPlot) *
                            mapping(; dodge_x=:idx_dgp => nonnumeric)
                        ) + (
                            mapping("edgescores_mean_min_theo1") *
                            visual(HLines; color=:grey) +
                            mapping("edgescores_mean_min_theo2") *
                            visual(HLines; color=:grey) +
                            mapping("edgescores_mean_max_theo") *
                            visual(HLines; color=:grey)
                        )
                    )
                fig = draw(
                    layers;
                    axis=(;
                        xticklabelrotation=pi / 4,
                        ylabel="Edge Score (Mean over …)",
                    ),
                    figure=(; size=(450, 600)),
                    legend=(; show=false),
                )
                display(fig)
                println()
            end

            layers =
                data(@chain dfhprangecheck begin
                    # Ugh, hardcoding 4 here is super ugly but whatev.
                    @rtransform :idx_ranks_top025 = 1:4
                    flatten([:ranks_top025, :idx_ranks_top025])
                end) *
                mapping(
                    :rank_edgescores_mean,
                    :ranks_top025;
                    color=:idx_ranks_top025,
                    layout=:param => (
                        x -> LaTeXString(
                            Plots.pretty(
                                Symbol(replace(x, r"^params.alg." => "")),
                            ),
                        )
                    ),
                ) *
                visual(Scatter) +
                (mapping(1 => "Min Rank") + mapping(16 => "Max Rank")) *
                visual(HLines; color=:grey)
            fig = draw(
                layers;
                axis=(;
                    xticklabelrotation=pi / 4,
                    xticksvisible=false,
                    xticklabelsvisible=false,
                    ylabel="Config Rank",
                    xlabel="DGP (sorted by Mean Edge Score)",
                ),
                figure=(; size=(450, 600)),
                # legend=(; show=false),
                legend=(
                    position=:top,
                    titleposition=:left,
                    framevisible=true,
                    padding=5,
                ),
            )
            display(fig)
            println()

            fpath = savename(
                dname_plots * "/ScatterPlotTopConfigParamRanks",
                (; alg, variant),
                "pdf",
            )
            safesave(fpath, fig)
            @info "Stored $alg $variant top config param ranks in $fpath ."

            layers =
                data(dfhprangecheck) * (
                    mapping(
                        :rank_edgescores_mean => "DGP (sorted by Mean Edge Score)",
                        :edgescores_mean => "Edge Score (Mean over Top Configs)";
                        layout=:param => (
                            x -> LaTeXString(
                                Plots.pretty(
                                    Symbol(replace(x, r"^params.alg." => "")),
                                ),
                            )
                        ),
                        dodge_x=:rank_edgescores_mean => nonnumeric,
                    ) *
                    visual(BarPlot) *
                    mapping(;)
                ) +
                data(
                    @chain dfhprangecheck begin
                        @by [:param] begin
                            :edgescores_mean_min_theo1 =
                                (only ∘ unique)(:edgescores_mean_min_theo1)
                            :edgescores_mean_min_theo2 =
                                (only ∘ unique)(:edgescores_mean_min_theo2)
                            :edgescores_mean_max_theo =
                                (only ∘ unique)(:edgescores_mean_max_theo)
                        end
                    end
                ) *
                visual(HLines) *
                (
                    mapping(
                        :edgescores_mean_min_theo1 => "Worst Case: Split";
                        color=direct("Worst Case: Split"),
                    ) +
                    mapping(
                        :edgescores_mean_min_theo2 => "Worst Case: One Edge";
                        color=direct("Worst Case: One Edge"),
                    ) +
                    mapping(
                        :edgescores_mean_max_theo => "Best Case: Central";
                        color=direct("Best Case: Central"),
                    )
                )
            fig = draw(
                layers;
                axis=(;
                    xticklabelrotation=pi / 4,
                    xticksvisible=false,
                    xticklabelsvisible=false,
                    yautolimitmargin=(0, 0.05),
                    ylabel="Edge Score (Mean over Top Configs)",
                ),
                figure=(; size=(450, 600)),
                # legend=(; show=false),
                legend=(
                    position=:top,
                    titleposition=:left,
                    framevisible=true,
                    padding=5,
                ),
            )
            display(fig)
            println()

            fpath = savename(
                dname_plots * "/BarPlotMeanEdgeScores",
                (; alg, variant),
                "pdf",
            )
            safesave(fpath, fig)
            @info "Stored $alg $variant top config mean edge scores in $fpath ."

            layers =
                data(
                    dfhprangecheck,
                    # @chain dfhprangecheck begin
                    #     # @rsubset $"params.dgp.rate_coverage_min" == 0.8
                    #     @groupby [:param]
                    #     @transform :rank_corspearmans =
                    #         ordinalrank(:corspearmans)
                    # end
                ) * (
                    mapping(
                        :rank_edgescores_mean => "DGP (sorted by Mean Edge Score)",
                        :corspearmans => "Spearman's Rank Correlation Coefficient";
                        layout=:param => (
                            x -> LaTeXString(
                                Plots.pretty(
                                    Symbol(replace(x, r"^params.alg." => "")),
                                ),
                            )
                        ),
                        dodge_x=:rank_edgescores_mean => nonnumeric,
                        color=:fires =>
                            sorter([
                                "Neither",
                                "Lower Bound",
                                "Upper Bound",
                                "Both",
                            ]) => "Which sentinels fire?",
                    ) *
                    visual(BarPlot) *
                    mapping(;)
                )
            fig = draw(
                layers;
                axis=(;
                    xticklabelrotation=pi / 4,
                    xticksvisible=false,
                    xticklabelsvisible=false,
                    yautolimitmargin=(0.05, 0.05),
                ),
                figure=(; size=(450, 600)),
                # legend=(; show=false),
                legend=(
                    nbanks=2,
                    position=:top,
                    titleposition=:left,
                    framevisible=true,
                    padding=5,
                ),
            )
            display(fig)
            println()

            fpath = savename(
                dname_plots * "/BarPlotCorSpearmanAndSentinels",
                (; alg, variant),
                "pdf",
            )
            safesave(fpath, fig)
            @info "Stored $alg $variant top config Spearman's correlation " *
                  "and sentinels in $fpath ."
        end
    end

    return nothing
end

"""
Due to the different grouping etc., it seemed difficult to retrofit
`best_config_changed_by` with a `:dgp` option (on second notice, it would have
been possible but I'm not gonna rewrite this now that it's done).

1. Get the best config for each DGP/training dataset/repetition.
2. At each eligible grid point × training dataset × repetition (a grid point is
   eligible if it's one of the grid points that all five DGPs were used in the
   prestudy from) there are 5 data points (5 DGPs).
   1. Count how often each config won on each of those 5 and compute the number
      DGP pairs for which different configs are favoured and the number of total
      pairs (which are 10 for 5 DGPs).
   2. Look at what config won the most often and how often (as a rate) that
      config won (mode frequency).
3. Aggregate per algorithm (i.e. across the eligible grid point × training
   dataset × repetition).
   1. The total rate of DGP pairs with different bes configs (i.e. a big
      pooling).
   2. The median and IQR of the different winner rate (from Step 2.1).
   3. The median and IQR of the mode frequencies (from Step 2.2).
   4. A stability score which is made up of three numbers: The rates of (grid
      points × training dataset × repetition) points with mode freqencies above
      0.8, in (0.8, 0.6] and below 0.6 (corresponding to “mode config is
      stable/borderline/unstable”).
"""
function best_config_changed_by_dgp(df)
    return df_ = @chain df begin
        # Very important as otherwise Kendall's τ etc. don't make sense.
        @orderby $"params.idxconfig"
        @groupby [
            "params.algorithm",
            "params.variant",
            # Group by these.
            "params.dgp.DX",
            "params.dgp.K",
            "params.dgp.rate_coverage_min",
            "params.run.seedtrain",
            "params.run.idx_rep",
            # DO in the first pass group by these to get the best configs per
            # DGP.
            "params.dgp.sha_condset",
            "params.dgp.seeddgp",
        ]
        @aside @assert all(combine(_, nrow).nrow .> 0)
        @combine $"idxconfig.best" =
            $"params.idxconfig"[argmin($"objective")]
        # 2nd pass: Do not group by `sha_condset, seeddgp` now.
        @groupby [
            "params.algorithm",
            "params.variant",
            # Group by these.
            "params.dgp.DX",
            "params.dgp.K",
            "params.dgp.rate_coverage_min",
            "params.run.seedtrain",
            "params.run.idx_rep",
        ]
        # DataFrameMeta's @astable makes it possible that
        # intermediate results can be used within the same begin…end
        # block.
        @combine @astable begin
            # Some runs may still be missing, let's be sure. Note that this does
            # not do extensive checking (but only checks cases where at least
            # one run exists), use checkprestudy.jl for more extensive checking.
            $"nruns_actual" = length($"params.dgp.DX")
            # Maximum number of pairwise comparisons.
            $"npairs_total" = binomial.($"nruns_actual", 2)
            # Count how often each config was the best.
            $"counts_idxconfig_best" = countmap($"idxconfig.best")

            # Pairs of Sobol' HPO runs at this grid point (and this
            # seedtrain/idx_rep) that agree about the winning config.
            $"npairs_same_winner" =
                sum(binomial.(values($"counts_idxconfig_best"), 2))
            $"npairs_different_winner" =
                $"npairs_total" .- $"npairs_same_winner"
            $"rate_different_winner" =
                $"npairs_different_winner" ./ $"npairs_total"

            # Let's compute the mode frequency (i.e. how often the
            # most-often-the-best config was the best).
            $"rate_mostwinning_wins" =
                maximum(values($"counts_idxconfig_best")) / $"nruns_actual"
        end

        # Since the prestudy is inhomogenous (i.e. for each grid point, two of
        # the DGPs are used for studying restart and dataset variance), filter
        # for cases where there are actually 5 runs. This corresponds to this
        # filter but is more robust (e.g. if runs are still missing, seeds are
        # changed, …):
        # @rsubset df_ $"params.run.seedtrain" == 100 &&
        #              $"params.run.idx_rep" == 1 &&
        #              $"params.dgp.rate_coverage_min" == 0.8
        @rsubset $"nruns_actual" == 5

        # So far, this was all per grid point but we actually want per
        # algorithm. Ergo, summarize.
        #
        # Note that `@astable` is like Haskell's `rec` and allows access of
        # just-created fields.
        @by ["params.algorithm", "params.variant"] @astable begin
            # A rough estimate of the probability that Sobol' HPO for this
            # algorithm variant is run on two different DGPs at the same DGP
            # grid point (with this many configs etc.), the two runs do not
            # agree about the winner.
            :rate_different_winner_pooled =
                sum(:npairs_different_winner) / sum(:npairs_total)

            # Since pooling hides heterogeneity across tasks, also note down
            # these.
            :median_rate_different_winner = median(:rate_different_winner)
            :iqrl_rate_different_winner =
                quantile(:rate_different_winner, 0.25)
            :iqru_rate_different_winner =
                quantile(:rate_different_winner, 0.75)

            :median_rate_mostwinning_wins = median(:rate_mostwinning_wins)
            :iqrl_rate_mostwinning_wins =
                quantile(:rate_mostwinning_wins, 0.25)
            :iqru_rate_mostwinning_wins =
                quantile(:rate_mostwinning_wins, 0.75)

            # Count how many of the 4 DGP groups may be considered stable or not
            # for this algorithm.
            :rate_stable =
                count(>=(0.8), :rate_mostwinning_wins) /
                length(:rate_mostwinning_wins)
            :rate_borderline =
                count(x -> 0.8 > x >= 0.6, :rate_mostwinning_wins) /
                length(:rate_mostwinning_wins)
            :rate_unstable =
                count(<(0.6), :rate_mostwinning_wins) /
                length(:rate_mostwinning_wins)
        end
    end
end

"""
See docstring of `best_config_changed_by_dgp`.
"""
function table_plot_best_config_stability_dgp(df)
    set_mytheme!()

    dfrates = best_config_changed_by_dgp(df)

    let dfrates_stacked =
            stack(dfrates, [:rate_stable, :rate_borderline, :rate_unstable])
        @rtransform! dfrates_stacked $"Stability" = replace(
            :variable,
            "rate_" => "",
            "stable" => "Stable",
            "borderline" => "Borderline",
            "unstable" => "Unstable",
        )
        layers =
            AOG.data(dfrates_stacked) *
            mapping(
                ("params.algorithm", "params.variant") =>
                    ((a, v) -> "$a ($v)") => "Algorithm Variant",
                :value => "Rate";
                color=:Stability =>
                    AOG.sorter(["Unstable", "Borderline", "Stable"]),
                stack=:Stability =>
                    AOG.sorter(reverse(["Unstable", "Borderline", "Stable"])),
            ) *
            visual(BarPlot)
        fig = draw(layers; axis=(; xticklabelrotation=pi / 4))

        fpath = savename(
            dname_plots * "/BarPlotBestConfigStabilityGridPoint",
            (;),
            "pdf",
        )
        safesave(fpath, fig)
        @info "Stored best config stability per grid point barplot in $fpath ."

        display(fig)
        println()
    end

    mapcols!(dfrates; cols=Not("params.algorithm", "params.variant")) do v
        return round.(v .* 100; digits=1)
    end
    @info "Changes to the winning config due to different " *
          "DGPs at the same grid point"

    fpath =
        savename(dname_plots * "/BestConfigStabilityGridPointLong", (;), "tex")
    safesave(fpath, LaTeXTable(dfrates))
    @info "Stored verbose DGP grid point stability estimates of best config " *
          "in $fpath ."

    @chain dfrates begin
        @select! Not(r"^rate_tasks_.*")
        @rename! begin
            $"Algorithm" = $"params.algorithm"
            $"Variant" = $"params.variant"
        end
        @select! begin
            :Algorithm
            :Variant
            :rate_different_winner_pooled
            :median_rate_different_winner
            :iqrl_rate_different_winner
            :iqru_rate_different_winner
            :median_rate_mostwinning_wins
            :iqrl_rate_mostwinning_wins
            :iqru_rate_mostwinning_wins
        end
    end

    fpath = savename(dname_plots * "/BestConfigStabilityGridPoint", (;), "tex")
    safesave(fpath, LaTeXTable(dfrates))
    @info "Stored DGP grid point stability estimates of best config in $fpath ."

    println("dfrates:")
    println(dfrates)
    println()

    return nothing
end

function check_mga_earlystopping(; reload=false)
    urlmlf = if gethostname() == "anaxagoras" || gethostname() == "sokrates"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    (; mlfruns, df) = loadorfetchdata(
        mlf,
        ["734102", "734104"];
        expname="prestudy",
        reload=reload,
    )

    display(df.var"params.study.ndatasets")

    @error "WAIT For run results that actually have restarts"

    Main.@infiltrate
    error("Infiltrated")

    return nothing
end
