using Accessors
using Combinatorics
using Dates
using Dictionaries
using KittyTerminalImages
using LandscapeSimple
using LaTeXStrings
using Serialization
using StatsBase

using RunRSLBench.Plots
using RunRSLBench.SupRB
using RunRSLBench.Utils
using RunRSLBench.Experiments

# I'm not sure any more why I needed these.
# include("configsuprb.jl")
include("_runprestudy.jl")

const dname = datadir("20-algorithms", "prestudy")

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    return serialize(filename, nt)
end

macro showall(arg)
    return quote
        show(stdout, "text/plain", $(esc(arg)))
    end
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

# 701547 SupRB only
# 701571 DT only
# 729174 DT only
function analyse(jobid; plots=true, reload=false, secondaryplots=false)
    @warn "Must fix not counting default rule in K"
    urlmlf = if gethostname() == "anaxagoras" || gethostname() == "sokrates"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    (; mlfruns, df) =
        loadorfetchdata(mlf, jobid; expname="prestudy", reload=reload)

    # Fix types. Unlikely to yield strange things but always check, e.g. by
    # `show(stdout, "text/plain", describe(df))`!
    mapcols!(MLFlowUtils.parseth, df)

    # @warn "Throwing away all DX>=9!"
    # df = @subset df $"params.dgp.DX" .< 9

    # For more straightforward grids in AOG plots. Don't need it rn.
    df = add_dgpidx(df)
    _df = deepcopy(df)

    # Print some progress stats.
    dgps_sel, git_dgps = prestudy_dgps()
    nrunsperconf = sum(dgps_sel.ndatasets .* dgps_sel.nreps)
    nruns = nrunsperconf * 2^m_prestudy
    @info "Analysing $(nrow(df)) / $nruns completed runs " *
          "(≈$(round(Int, nrow(df)/nruns*100))%)."

    # Plot duration distribution.
    if plots
        fig = draw(
            data(df) *
            mapping("duration" => (x -> Dates.value(x) / 1000 / 60)) *
            AOG.histogram(; bins=30);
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

    Main.@infiltrate
    error("Infiltrated!")

    (; df, path) = readarrowartifact(
        "hoffmada@oc-compute03.informatik.uni-augsburg.de",
        df[1, :].artifact_uri,
        "df_train_pred.arrow",
    )

    # TODO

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

"""
    readarrowartifact(userhost, artifact_uri, fname)

Given an artifact URI and SSH login information (supplied to the `ssh` as the
`user@host` info), try to copy the given file to a local temporary file using
SSH, interpret it as an mmapped Arrow file and return that as a `DataFrame`.

# Important security notice

We put `userhost` directly into the `ssh` command where `user@hostname` is
typically put. While Julia's handling of backtick stuff leads to some
sanitization, this is probably unsafe nevertheless, so *don't expose this*.
"""
function readarrowartifact(userhost, artifact_uri, fname)
    fpath = "$artifact_uri/$fname"

    # Check whether the file exist.
    if !success(`ssh $userhost "test -f $fpath"`; wait=true)
        println("File does not exist on the remote server.")
        return missing
    else
        # Create a temporary file.
        path, io = mktemp()

        # Copy from the remote path.
        open(`ssh $userhost "cat $fpath"`) do ssh_io
            return write(io, ssh_io)
        end
        close(io)

        df = DataFrame(Arrow.Table(path))
        return (; df, path)
    end
end
