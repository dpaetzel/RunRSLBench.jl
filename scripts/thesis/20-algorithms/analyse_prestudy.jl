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

_prettyparam(param) =
    (Plots.pretty ∘ Symbol)(replace(param, r"^params.alg." => ""))

groupby_algvar = ["params.algorithm", "params.variant"]

groupby_dgp = [
    # Keep these.
    "params.dgp.DX",
    "params.dgp.K",
    "params.dgp.rate_coverage_min",
    "params.study.ndatasets",
    "params.study.nreps",
    # Group by these.
    "params.dgp.sha_condset",
    "params.dgp.seeddgp",
]

function analyse(; plots=true, reload=false, yall=false)
    urlmlf = if gethostname() == "anaxagoras" || gethostname() == "sokrates"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    df = loadorfetchusable(mlf, "prestudy"; reload=reload)

    # Fix types. Unlikely to yield strange things but always check, e.g. by
    # `show(stdout, "text/plain", describe(df))`!
    mapcols!(MLFlowUtils.parseth, df)

    # Only consider tasks that 3×3 runs were performed on.
    df = @rsubset df $"params.study.nreps" == 3 &&
                $"params.study.ndatasets" == 3

    # First analysis. Note that this analysis of variance by restarts requires
    # restarts/repetitions to not yet be summarized (which is done for the
    # remaining analyses since it's how the config selection is done). Hence the
    # `deepcopy` and `sumrepsby=nothing` branch.
    if yall || confirm("Analyse HPO stability wrt restarts?")
        # Do not change `df`, use a local copy.
        #
        # Don't analyse the inferior MGA fitness here.
        let df = @rsubset deepcopy(df) (
                $"params.algorithm" != "MGA" ||
                $"params.alg.fixed.fiteval" != "NegAIC"
            )

            # Do not summarize across reps for this (obviously).
            df, (; obj1, obj2) = addhpoobj(df; sumrepsby=nothing)
            # Add domination info using the untransformed scales.
            adddom!(df, [obj1, obj2]; maxconfigs=32)
            # Add ranks.
            addranks!(df; maxconfigs=32)

            # Investigate how important restarts are for HPO. See [[Do I need to
            # restart for same dataset?]] and the docstrings of these steps.
            #
            # 1. Kendall's W over all configs (i.e. not just the best one).
            plot_kendalls_w(
                config_order_correlation_over_restarts(df);
                xlabel="Kendall's W of Configuration Rankings Across Restarts",
                ylabel="Fraction of Datasets",
            )

            # 2. Count how often (across all datasets) the winning config
            # changes due to restarts for each alg variant.
            table_plot_best_config_stability(
                best_config_changed_by(df, :restart),
            )
        end
    end

    # Plot durations as well before summarizing across reps.
    if yall || confirm("Plot durations?")
        plotduration(df)
    end

    @info "Summarizing across restarts, adding HPO objectives …"
    # For all other analyses, summarize across reps.
    df, (; obj1, obj2) = addhpoobj(df; sumrepsby=mean)
    @info "Adding domination info …"
    # Add domination info.
    adddom!(df, [obj1, obj2]; maxconfigs=32)
    @info "Adding config ranks …"
    # Add ranks.
    addranks!(df; maxconfigs=32)

    # For more straightforward grids in AOG plots.
    add_dgpidx!(df)

    # Do the crude preliminary MGA comparison analysis.
    if yall || confirm("Compare MGA fitness functions?")
        analyse_MGA_fitness_variants(df)
    end

    # Since the NegAIC fitness variant is inferior, we don't use it for the
    # remaining analysis.
    df = @rsubset df $"params.algorithm" != "MGA" ||
                $"params.alg.fixed.fiteval" != "NegAIC"

    # Remaining analyses.

    if yall ||
       confirm("Analyse HPO stability if different dataset from same DGP?")

        # Investigate how important multiple datasets are for HPO. See [[Do I need
        # to use multiple datasets per DGP?]] and the docstrings of these steps.
        #
        # 1. Kendall's W over all configs (i.e. not just the best one).
        plot_kendalls_w(
            config_order_correlation_over_datasets(df);
            xlabel="Kendall's W of Configuration Rankings Across Datasets",
            ylabel="Fraction of Data-Generating Processes",
        )
        # 2. Count how often (across all datasets) the winning config
        # changes due to different datasets for each alg variant.
        table_plot_best_config_stability(best_config_changed_by(df, :dataset))
    end

    if yall || confirm("Analyse HP ranges for being reasonable?")
        analyse_hplandscape(df)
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

function plotduration(df)
    set_mytheme!()

    # Plot duration distribution.
    layers =
        data(df) *
        mapping(
            ("params.algorithm", "params.variant") => ((a, v) -> "$a.$v"),
            "duration" => (x -> Dates.value(x) / 1000 / 60) => "Runtime [min]",
        ) *
        mapping(; row="params.dgp.DX" => nonnumeric) *
        visual(BoxPlot)
    fig = draw(layers; axis=(; xticklabelrotation=pi / 4))
    display(fig)
    safesave(
        plotsdir("analyse_rundton", savename("BoxPlotDuration", (;), "pdf")),
        fig,
    )
    println()

    return nothing
end

"""
For each algorithm × variant, compute for each DGP × training dataset Kendall's
W of the config orderings of the different restarts.
"""
function config_order_correlation_over_restarts(df)
    coloverwhat = "params.run.idx_rep"
    ncol = "params.study.nreps"

    let df = @chain df begin
            # Very important as otherwise Kendall's W etc. don't make
            # sense.
            @orderby $"params.idxconfig"
            # In particular, do NOT group by `coloverwhat`. This yields groups
            # of size `nconfigs * nreps`.
            @groupby [
                groupby_dgp...,
                groupby_algvar...,
                # Group by dataset as well, summarizing across datasets does not
                # seem to make sense for this.
                "params.run.seedtrain",
            ]
            @aside @assert all(combine(_, nrow).nrow .> 0)
            combine(_) do sdf
                sdf = @chain sdf begin
                    @select begin
                        $"params.idxconfig"
                        $coloverwhat
                        $"hpo.rank"
                    end
                    disallowmissing
                end

                # Transform the DataFrame such that there is one column
                # per value of `coloverwhat` (and one column for
                # `"params.idxconfig"`).
                sdf = unstack(sdf, coloverwhat, "hpo.rank")
                # Just to be sure (missings could have crept in in the unstack).
                disallowmissing!(sdf)

                # Not sure how important this really is here but let's
                # rather be sure (I think object ordering may not matter
                # as long as it is consistent across judges?).
                sdf = @orderby sdf $"params.idxconfig"
                mat = Matrix(@select sdf Not("params.idxconfig"))
                return (; kendalls_w=Utils.kendalls_w(mat))
            end
        end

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

        # There should be one row per combination of these.
        @assert nrow(df) == nrow(
            unique(
                df,
                [
                    "params.algorithm",
                    "params.variant",
                    "params.dgp.seeddgp",
                    "params.run.idx_rep",
                ],
            ),
        )

        return df
    end
end

"""
Like `config_order_correlation_over_restarts(df)` but assumes that restarts were
summarized by mean and looks at correlation over different datasets sampled from
the same DGP.
"""
function config_order_correlation_over_datasets(df; ndatasets_expected=3)
    # TODO Remove duplication with `config_order_correlation_over_restarts` but
    # for simplicity's sake maybe just keep it as it is

    # Sanity check whether reps have been summarized.
    @assert all(==(df.var"params.run.idx_rep"[1]), df.var"params.run.idx_rep")

    # Make sure these were run on 3 datasets.
    @assert all(==(ndatasets_expected), df.var"params.study.ndatasets")

    coloverwhat = "params.run.seedtrain"
    ncol = "params.study.ndatasets"

    nconfigs = maximum(df.var"params.idxconfig")

    let df = @chain df begin
            # Very important as otherwise Kendall's W etc. don't make
            # sense.
            @orderby $"params.idxconfig"
            # In particular, do NOT group by `coloverwhat`.
            @groupby [groupby_dgp..., groupby_algvar...]
            # More sanity checking.
            @aside begin
                neqexpected = count(
                    combine(_, nrow).nrow .!= ndatasets_expected * nconfigs,
                )
                if neqexpected > 0
                    @warn "Number of configs not run $ndatasets_expected " *
                          "times: $neqexpected"
                    @warn "May be OK, though (some may not have been " *
                          "repeated intentionally)"
                end
            end
            combine(_) do sdf
                sdf = @chain sdf begin
                    @select begin
                        $"params.idxconfig"
                        $coloverwhat
                        $"hpo.rank"
                    end
                    disallowmissing
                end

                # Transform the DataFrame such that there is one column
                # per value of `coloverwhat` (and one column for
                # `"params.idxconfig"`).
                sdf = unstack(sdf, coloverwhat, "hpo.rank")
                # Just to be sure (missings could have crept in in the unstack).
                disallowmissing!(sdf)

                # Not sure how important this really is here but let's
                # rather be sure (I think object ordering may not matter
                # as long as it is consistent across judges?).
                sdf = @orderby sdf $"params.idxconfig"
                mat = Matrix(@select sdf Not("params.idxconfig"))
                return (; kendalls_w=Utils.kendalls_w(mat))
            end
        end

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

        # There should be one row per combination of these.
        @assert nrow(df) == nrow(
            unique(
                df,
                ["params.algorithm", "params.variant", "params.dgp.seeddgp"],
            ),
        )

        return df
    end
end

"""
If `changedbywhat=:dataset`, then swap dataset and restart in this description.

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
function best_config_changed_by_restart(df)
    if changedbywhat ∉ [:dataset, :restart]
        error("changedbywhat=$changedbywhat not supported")
    end

    # Check whether data was summarized over restarts/repetitions.
    if changedbywhat == :dataset
        # Sanity check whether reps have been summarized.
        @assert all(
            ==(df.var"params.run.idx_rep"[1]),
            df.var"params.run.idx_rep",
        )
    elseif changedbywhat == :restart
        # Ensure that there is variance in the repetitions.
        @assert any(
            !=(df.var"params.run.idx_rep"[1]),
            df.var"params.run.idx_rep",
        )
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
            groupby_dgp...,
            groupby_alg...,
            # Always group by the other.
            colnotchangedby,
            # In the first pass DO group by "colchangedby" to
            # compute the best config for this.
            colchangedby,
        ]
        @aside @assert all(combine(_, nrow).nrow .> 0)
        @combine $"idxconfig.best" = $"params.idxconfig"[argmin($"hpo.rank")]
        # 2nd pass: Do not group by colchangedby now.
        @groupby [groupby_dgp..., groupby_alg..., colnotchangedby]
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

function plot_kendalls_w(df; xlabel, ylabel)
    set_mytheme!()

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

        # Note that (so far) only 3 DGPs per DX×K that were run with the 3×3
        # scheme (1 with rcm=0.5, 2 with rcm=0.8), there are only 3 values for
        # Kendall's W per DX×K.
        #
        # This can be checked with:
        #
        # @chain df begin
        #     @groupby [
        #         "params.dgp.DX",
        #         "params.dgp.K",
        #         "params.algorithm",
        #         "params.variant",
        #     ]
        #     combine(_, nrow)
        # end

        # I've picked the colour by inspecting the objects.
        # string(contents(fig.figure[1,1])[1].bottomspinecolor[])
        layers =
            AOG.mapping([0.2]) * visual(
                HLines;
                color=Makie.RGBAf(0.6627451, 0.6627451, 0.6627451, 0.5),
                linewidth=1.0,
            ) +
            AOG.data(
                @chain df begin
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
        fig = draw(layers; axis=(; ylabel, yticks=[0.0, 0.2, 0.5, 1.0]))

        fpath =
            dname_plots *
            "/" *
            savename(
                "ECDFKendallsW",
                (; overwhat=:restart, bygridpoint),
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

        fpath =
            dname_plots *
            "/" *
            savename(
                "BarPlotBestConfigAgreementRates",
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

    fpath =
        dname_plots *
        "/" *
        savename("BestConfigStabilityLong", (; changedbywhat), "tex")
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

    fpath =
        dname_plots *
        "/" *
        savename("BestConfigStability", (; changedbywhat), "tex")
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

function analyse_hplandscape(df)
    set_mytheme!()

    for alg in unique(df.var"params.algorithm")
        df_ = @rsubset df $"params.algorithm" == alg
        for variant in unique(df_.var"params.variant")
            @show alg variant

            @info "Building DataFrame …"

            # Get the hyperparameters that are configured to vary in the
            # prestudy.
            hps = hpvarynames(alg, variant)
            # Add MLFlow's prefix to the params.
            hps = "params.alg." .* string.(hps)
            # Check whether the params varying acc. to MLFlow match the ones
            # configured in the prestudy.
            hps_ = intersect(string.(propertynames(df)), hps)
            if sort(union(hps, hps_)) != sort(hps_)
                @warn "Some hyperparameters, $(setdiff(hps, hps_)), are " *
                      "not in MLflow but in hpvarynames!"
            end
            hps = hps_

            dfvariant = @chain df begin
                @rsubset $"params.algorithm" == alg
                @rsubset $"params.variant" == variant
                @select Cols(
                    groupby_dgp,
                    "idx_dgp",
                    "params.idxconfig",
                    # Keep this algorith variant's parameters.
                    hps,
                    # Keep everything else as well (`Cols` by default selects
                    # the union of its arguments).
                    !startswith(r"params\."),
                )
            end
            #     @aside @info "Since prelim data looks like that's OK, " *
            #                  "only considering a single (the first) dataset " *
            #                  "per DGP here!"
            #     @rsubset $"params.run.seedtrain" == 100
            #     # Compute mean and median objective value (over reps) per
            #     # configuration.
            #     #
            #     # Summarize objective values across reps by *not* grouping by
            #     # `"params.run.idx_rep"`.
            #     @groupby Cols([
            #         "params.dgp.DX",
            #         "params.dgp.K",
            #         "params.dgp.rate_coverage_min",
            #         "params.dgp.sha_condset",
            #         "params.dgp.seeddgp",
            #         "idx_dgp",
            #         "params.idxconfig",
            #         hps...,
            #     ])
            #     @combine begin
            #         # Per configuration mean and median objective value,
            #         # summarized over reps.
            #         :rank_mean = mean($"hpo.rank")
            #         :rank_median = median($"hpo.rank")
            #     end
            # end

            # @warn "Unclear whether rank_mean and rank_median make sense, rather use df_summarize_reps"

            mapcols!(dfvariant; cols=r"params\.alg\..*") do v
                return disallowmissing(parse.(Float64, v))
            end

            # Analyse the top 5 configs acc. to objective.
            nbest = 5

            dfhprangecheck = @chain dfvariant begin
                @groupby [groupby_dgp..., "idx_dgp", "params.run.seedtrain"]
                # Get the top 25% of configs.
                combine(_) do sdf
                    nconfs = length(sdf.var"hpo.rank")

                    # Compute indices of the top configs. `idxs_top[i]` is the
                    # index of the i'th best config.
                    idxs_top = sortperm(
                        sdf.var"hpo.rank";
                        alg=PartialQuickSort(1:nbest),
                    )[1:nbest]

                    # Compute a simple correlation and edge rank sentinel for
                    # each parameter.
                    ncheck = 5
                    λrankslow, λrankshigh =
                        1:ncheck, ((nconfs - ncheck + 1):nconfs)
                    thresh_spearman = 0.4
                    # I don't trust the following code yet
                    Main.@infiltrate
                    error("Infiltrated")

                    dfout = @chain DataFrame(; param=hps) begin
                        @rtransform @astable begin
                            # Also store the `nbest` used for later reference.
                            :nbest = nbest

                            # For each hyperparameter λ, compute λ-ranks for all
                            # configs (`:param` is macro-ed to the param value
                            # in the current row in `dfout`). Ranks by mean
                            # objective are just called ranks whereas ranks by
                            # hyperparameter λ are called λ-ranks.
                            :λranks = ordinalrank(sdf[:, :param])

                            :λranks_topconfs = :λranks[idxs_top]

                            # Compute Spearman's correlation between the current
                            # param (`:param` is macro-ed to the param value in
                            # the current row in `dfout`) and the objective.
                            :corspearmans = corspearman(
                                # parse.(
                                #     Float64,
                                #     disallowmissing(sdf[:, :param]),
                                # ),
                                sdf[:, :param],
                                sdf[:, "hpo.rank"],
                            )

                            # Check whether more than 3 low (high) λ-ranks
                            # are part of the top (by mean objective) ranks.
                            :lboundhugged =
                                count(λrankslow .∈ Ref(:λranks_topconfs)) > 2
                            :uboundhugged =
                                count(λrankshigh .∈ Ref(:λranks_topconfs)) > 2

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
                        @select Not(:λranks)
                    end

                    return dfout
                end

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
            end

            layers =
                data(@chain dfhprangecheck begin
                    # This pairs them correctly because
                    #
                    # :λranks_topconfs = :λranks[idxs_top]
                    #
                    # and idxs_top is sorted correctly.
                    @rtransform :idx_ranks_top = 1:(:nbest)
                    flatten([:λranks_topconfs, :idx_ranks_top])
                end) *
                mapping(
                    :idx_dgp,
                    :λranks_topconfs;
                    color=:idx_ranks_top => "Config Rank (lower is better)",
                    layout=:param => (
                        x -> LaTeXString(
                            Plots.pretty(
                                Symbol(replace(x, r"^params.alg." => "")),
                            ),
                        )
                    ),
                ) *
                visual(Scatter) +
                (mapping(1 => "Min Rank") + mapping(32 => "Max Rank")) *
                visual(HLines; color=:grey)
            fig = draw(
                layers;
                facet=(; linkxaxes=:none),
                axis=(;
                    xticklabelrotation=pi / 4,
                    xticksvisible=false,
                    xticklabelsvisible=false,
                    ylabel="Parameter Value Rank",
                    xlabel="DGP",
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
            fpath =
                dname_plots *
                "/" *
                savename(
                    "ScatterPlotTopConfigParamRanks",
                    (; alg, variant),
                    "pdf",
                )
            safesave(fpath, fig)
            @info "Stored $alg $variant top config param ranks in $fpath ."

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
                        :idx_dgp => "DGP",
                        :corspearmans => "Spearman's Rank Correlation Coefficient";
                        layout=:param => (
                            x -> LaTeXString(
                                Plots.pretty(
                                    Symbol(replace(x, r"^params.alg." => "")),
                                ),
                            )
                        ),
                        dodge_x=:idx_dgp => nonnumeric,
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

            fpath =
                dname_plots *
                "/" *
                savename(
                    "BarPlotCorSpearmanAndSentinels",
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
Crude preliminary comparison of MGA fitness variants.
"""
function analyse_MGA_fitness_variants(df)
    set_mytheme!()

    let df = @chain deepcopy(df) begin
            @rsubset $"params.algorithm" == "MGA"

            # Fix missings with default values.
            @rtransform $"params.alg.mutate_p_copy" = ifelse(
                ismissing($"params.alg.mutate_p_copy"),
                MGARegressor().mutate_p_copy,
                $"params.alg.mutate_p_copy",
            )
        end
        @info "Contrasting different runtimes for different fitness variants …"
        display(
            unstack(
                (@by df ["params.dgp.DX", "params.variant"] begin
                    :μduration =
                        Dates.canonicalize.(
                            Millisecond.(
                                round.(
                                    Int,
                                    mean(Dates.value.($"duration.repmean")),
                                )
                            )
                        )
                end),
                "params.variant",
                :μduration,
            ),
        )

        # Strip fitness from variant name, will use dedicated fiteval column to
        # get it.
        @rtransform! df $"params.variant" = "*-" * $"params.variant"[4:end]

        label_fiteval = "Fitness Function"
        fig = Figure()
        grid = draw!(
            fig,
            data(df) *
            mapping(
                "params.variant" => "Algorithm Variant",
                "duration.repmean" =>
                    (
                        x -> Dates.value(x) / 1000 / 60
                    ) => "Duration (min), Mean Across Restarts";
                row="params.dgp.DX" => Plots.prettyval(:DX),
                dodge="params.alg.fixed.fiteval" =>
                    Plots.pretty_nolatex => label_fiteval,
                color="params.alg.fixed.fiteval" =>
                    Plots.pretty_nolatex => label_fiteval,
            ) *
            # AOG.histogram(; bins=30);
            visual(BoxPlot);
            facet=(; linkxaxes=:none),
        )
        legend!(
            fig[1, 1],
            grid;
            tellheight=false,
            tellwidth=false,
            halign=:left,
            valign=:top,
            margin=(10, 10, 10, 0),
        )
        display(fig)
        println()

        @info "Estimating total study runtime …"
        # Mean runtime of fs fitness.
        μ = Millisecond(
            round(
                Int,
                mean(
                    Dates.value.(
                        (@rsubset df $"params.alg.fixed.fiteval" ==
                                     "WeightedSum")[
                            :,
                            "duration.repmean",
                        ]
                    ),
                ),
            ),
        )
        μfa = Millisecond(
            round(
                Int,
                mean(
                    Dates.value.(
                        (@rsubset df $"params.alg.fixed.fiteval" == "NegAIC")[
                            :,
                            "duration.repmean",
                        ]
                    ),
                ),
            ),
        )
        total(μ) =
            μ *
            # Number of DGPs.
            160 *
            # Number of datasets.
            # 3 *
            1 *
            # Number of repeats.
            3 *
            # Number of variants.
            5 *
            # Number of configs to test.
            64 /
            # Parallelization factor. (Actually 48 but I gotta leave space for
            # others.)
            32
        @info "Assuming mean of selected DX∈{5,8} is similar to mean of " *
              "DX∈{2,5,8,11}, roughly extrapolated total runtime of fs variant: " *
              "$(Dates.canonicalize(total(μ)))."
        @info "Assuming mean of selected DX∈{5,8} is similar to mean of " *
              "DX∈{2,5,8,11}, roughly extrapolated total runtime of fa variant: " *
              "$(Dates.canonicalize(total(μfa)))."

        for what in [
            "hpo.objective",
            "metrics.absolute_error.mean.holdout_mean.repmean",
            "metrics.convscore.repmean",
            "metrics.nrules_incldefault.repmean",
            "metrics.dissimilarity.repmean",
        ]
            fig = Figure()
            grid = draw!(
                fig,
                data(df) *
                mapping(
                    "params.variant" => "Algorithm Variant",
                    what;
                    row="params.dgp.DX" => Plots.prettyval(:DX),
                    dodge="params.alg.fixed.fiteval" =>
                        Plots.pretty_nolatex => label_fiteval,
                    color="params.alg.fixed.fiteval" =>
                        Plots.pretty_nolatex => label_fiteval,
                ) *
                # AOG.histogram(; bins=30);
                visual(BoxPlot);
                facet=(; linkxaxes=:none),
            )
            legend!(
                fig[1, 1],
                grid;
                tellheight=false,
                tellwidth=false,
                halign=:left,
                valign=:top,
                margin=(10, 10, 10, 0),
            )
            display(fig)
            println()
        end

        @chain df begin
            @groupby ["params.dgp.DX", "params.alg.fixed.fiteval"]
            @combine :cor_finalK_duration = corspearman(
                $"metrics.nrules_incldefault.repmean",
                Dates.value.($"duration.repmean"),
            )
        end

        @chain df begin
            @groupby ["params.dgp.DX", "params.alg.fixed.fiteval"]
            @combine :cor_dgpK_finalK = corspearman(
                $"params.dgp.K",
                $"metrics.nrules_incldefault.repmean",
            )
        end

        # For more straightforward grids in AOG plots. Don't need it rn.
        add_dgpidx!(df)

        let _df = df, df = best_config_changed_by_variant(df)
            layers =
                AOG.data(df) *
                AOG.mapping(
                    "idx_dgp",
                    "rate_different_winner";
                    row="params.dgp.DX" => Plots.prettyval(:DX),
                    col="params.dgp.K" => Plots.prettyval(:K),
                ) *
                visual(BarPlot)
            fig = draw(layers)
            display(fig)
            println()

            layers =
                AOG.data(df) *
                AOG.mapping(
                    "idx_dgp",
                    "agreement_best5";
                    row="params.dgp.DX" => Plots.prettyval(:DX),
                    col="params.dgp.K" => Plots.prettyval(:K),
                ) *
                visual(BarPlot)
            fig = draw(layers)
            display(fig)
            println()
        end
    end

    return nothing
end

# TODO Extract this to analyse_prestudy.jl
"""
For each DGP × training dataset seed × restart, look at best config (by index)
agreement across MGA variants.

There are two things computed: the rate of agreement on the winning config and
the size of the intersection of the 5 (5 variants) vectors of top-5 config
indices. If the latter is 0 then no agreement at all and if it's 5 it means that
all 5 variants have the same top-5 (albeit possibly in different order). This is
simply divided by 5 then to get something in [0, 1] (1 meaning full agreement).
"""
function best_config_changed_by_variant(df)
    return @chain df begin
        # Very important as otherwise Kendall's τ etc. don't make sense.
        @orderby $"params.idxconfig"

        # TODO Consider to compare top 10% or something instead of only best

        # 1st pass: Compute best config per variant.
        @groupby vcat(
            groupby_dgp,
            [
                "idx_dgp",
                "params.algorithm",
                "params.run.idx_rep",
                "params.run.seedtrain",
                # DO in the first pass group by "variant" to compute the best
                # config for this.
                "params.variant",
            ],
        )
        @aside @assert all(combine(_, nrow).nrow .> 0)
        @combine begin
            $"idxconfig.best" = $"params.idxconfig"[argmin($"hpo.rank")]
            $"idxconfig.best5" = Ref(
                $"params.idxconfig"[partialsortperm($"hpo.rank", 1:5)[1:5]],
            )
        end

        # 2nd pass: Do NOT group by variant now to be able to combine across
        # variants.
        @groupby vcat(
            groupby_dgp,
            [
                "idx_dgp",
                "params.algorithm",
                "params.run.idx_rep",
                "params.run.seedtrain",
            ],
        )
        # DataFrameMeta's @astable makes it possible that
        # intermediate results can be used within the same begin…end
        # block.
        @combine @astable begin
            # Some runs may still be missing, let's be sure. Note
            # that this does not do extensive checking (but only
            # checks cases where at least one run exists), use
            # checkprestudy.jl for more extensive checking.
            $"nvariants_actual" = length($"params.variant")
            # Maximum number of pairwise comparisons for this number of
            # variants.
            $"npairs_total" = binomial.($"nvariants_actual", 2)
            # Count how often each config was the best.
            $"counts_idxconfig_best" = countmap($"idxconfig.best")
            $"npairs_same_winner" =
                sum(binomial.(values($"counts_idxconfig_best"), 2))
            $"npairs_different_winner" =
                $"npairs_total" .- $"npairs_same_winner"
            $"rate_different_winner" =
                $"npairs_different_winner" ./ $"npairs_total"

            # Number of top-5 configs (by index) shared between variants.
            $"shared_best5" = Ref(reduce(intersect, $"idxconfig.best5"))
            $"n_shared_best5" = length(getindex($"shared_best5"))
            $"agreement_best5" = $"n_shared_best5" ./ 5
        end
    end
end

# If you want to try whether domination/rank computation works as intended, you
# can use this.
function showdom(rng, df; colholdout, colnrules, scaled=false)
    scaled = scaled ? ".scaled" : ""
    disallowmissing!(
        df,
        [
            colholdout * scaled,
            colnrules * scaled,
            "params.dgp.mae_ideal" * scaled,
            "params.dgp.Kp1_ideal" * scaled,
        ],
    )
    groups = @groupby df Cols(
        groupby_dgp,
        groupby_algvar,
        "params.run.seedtrain",
        "params.run.idx_rep",
    )
    fig = Figure(; size=(300, 450))
    scat = nothing
    for (idx, i) in enumerate(rand(rng, 1:length(groups), 5))
        grp = groups[i]
        ax = Axis(fig[idx, 1])
        scat = scatter!(
            ax,
            grp[:, colholdout * scaled],
            grp[:, colnrules * scaled];
            # color=grp[:, "metrics.isdominated"],
            color=grp[:, "rank"],
        )
        scatter!(
            ax,
            unique(grp[:, "params.dgp.mae_ideal" * scaled]),
            unique(grp[:, "params.dgp.Kp1_ideal" * scaled]);
            marker=:star5,
        )
        scatter!(
            ax,
            (grp[argmin(grp.rank), colholdout * scaled]),
            (grp[argmin(grp.rank), colnrules * scaled]);
            marker=:diamond,
        )
    end
    Colorbar(fig[(begin + 1):(end - 1), 2], scat; label="Rank")
    display(fig)
    return println()
end
