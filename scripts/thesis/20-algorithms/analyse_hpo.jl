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

include("_runhpo.jl")

const dname = datadir("20-algorithms", "analyse_hpo")
const dname_plots = plotsdir("analyse_hpo")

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
    # Group by these.
    "params.dgp.sha_condset",
    "params.dgp.seeddgp",
]

function analyse(; plots=true, reload=false, yall=false)
    dir_df = datadir("20-algorithms", "analyse_hpo")
    mkpath(dir_df)
    fpath_df = dir_df * "/" * savename("df", (;), "arrow")

    df = if !reload && isfile(fpath_df)
        @info "Deserializing existing DataFrame from $fpath_df …"
        DataFrame(Arrow.Table(fpath_df))
    else
        if reload
            @info "Reload requested, building afresh …"
        else
            @info "Serialized DataFrame not found, building afresh …"
        end

        df = loadhpo(; reload)

        @info "Summarizing across restarts, adding HPO objectives …"
        df, (; obj1, obj2) = addhpoobj(df; sumrepsby=mean)

        nconfigs = 64
        maxconfigs = nconfigs

        @info "Adding domination info …"
        adddom!(df, [obj1, obj2]; maxconfigs)

        @info "Adding config ranks …"
        addranks!(df; maxconfigs)

        @info "Built HPO DataFrame."
        Arrow.write(fpath_df, df)
        @info "Wrote DataFrame to $fpath_df."
        df
    end

    if yall || confirm("Analyse HP ranges for being reasonable?")
        analyse_hplandscape(df)
    end

    @info "Computing top configs per algorithm × variant × dataset …"
    df_topconfigs = @chain df begin
        # hpo.rank already considers both domination and objective value.
        @orderby $"hpo.rank"
        @groupby vcat(groupby_algvar, groupby_dgp)
        combine(first)
    end

    Arrow.write(Experiments.fpath_dftop, df_topconfigs)
    @info "Wrote top configs to $(Experiments.fpath_dftop)."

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

            # Get the hyperparameters that are configured to vary in HPO.
            hps = hpvarynames(alg, variant)
            # Add MLFlow's prefix to the params.
            hps = "params.alg." .* string.(hps)
            # Check whether the params varying acc. to MLFlow match the ones
            # configured in HPO.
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
                    "params.idxconfig",
                    # Keep this algorithm variant's parameters.
                    hps,
                    # Keep everything else as well (`Cols` by default selects
                    # the union of its arguments) but not other algorithm
                    # parameters.
                    !startswith(r"params\.alg\."),
                )
            end

            # The `params.alg.*` columns that were selected do not contain
            # missings because they all belong to the alg var combo we use.
            mapcols!(dfvariant; cols=r"params\.alg\..*") do v
                return disallowmissing(v)
            end

            # Analyse the top 5 configs acc. to objective.
            nbest = 5

            dfhprangecheck = @chain dfvariant begin
                @groupby [groupby_dgp..., "params.run.seedtrain"]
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

                    dfout = @chain DataFrame(; param=hps) begin
                        @rtransform @astable begin
                            # Also store the `nbest` used for later reference.
                            :nbest = nbest

                            # 1. Compute Spearman's correlation between the
                            # current param (`:param` is macro-ed to the param
                            # value in the current row in `dfout`) and the
                            # objective.
                            :corspearmans = corspearman(
                                sdf[:, :param],
                                sdf[:, "hpo.rank"],
                            )

                            # 2. Check whether more than 3 low (high) λ-ranks
                            # are part of the top (by mean objective) ranks.
                            #
                            # For each hyperparameter λ, compute λ-ranks for all
                            # configs (`:param` is macro-ed to the param value
                            # in the current row in `dfout`). Ranks by mean
                            # objective are just called ranks whereas ranks by
                            # hyperparameter λ are called λ-ranks.
                            :λranks = ordinalrank(sdf[:, :param])
                            :λranks_topconfs = :λranks[idxs_top]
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

                    @assert nrow(dfout) == length(hps)

                    return dfout
                end

                # Create labels for plotting.
                @rtransform :fires =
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

            # Sort each :param group by Spearman's and add indices per dataset
            # for plotting.
            dfhprangecheck = @chain dfhprangecheck begin
                @groupby :param
                combine(_) do sdf
                    sdf = sort(sdf, :corspearmans)
                    # Add an index per dataset for plotting.
                    sdf[!, :idx_dataset] = groupindices(
                        groupby(
                            sdf,
                            [
                                "params.dgp.sha_condset",
                                "params.dgp.seeddgp",
                                "params.run.seedtrain",
                            ],
                        ),
                    )
                    return sdf
                end
            end

            layers =
                data(@chain dfhprangecheck begin
                    # This pairs them correctly because
                    #
                    # :λranks_topconfs = :λranks[idxs_ranks_top]
                    #
                    # and idxs_ranks_top is sorted correctly.
                    @rtransform :idx_ranks_top = 1:(:nbest)
                    flatten([:λranks_topconfs, :idx_ranks_top])
                end) *
                mapping(
                    :idx_dataset => presorted,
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
                (mapping(1 => "Min Rank") + mapping(64 => "Max Rank")) *
                visual(HLines; color=:grey)
            fig = draw(
                layers;
                facet=(; linkxaxes=:none),
                axis=(;
                    xticklabelrotation=pi / 4,
                    xticksvisible=false,
                    xticklabelsvisible=false,
                    ylabel="Parameter Value Rank",
                    xlabel=L"\textbf{Dataset (sorted by Spearman's $\rho$)}",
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
                data(dfhprangecheck) * (
                    mapping(
                        :idx_dataset =>
                            presorted =>
                                L"\textbf{Dataset (sorted by Spearman's $\rho$)}",
                        :corspearmans => "Spearman's Rank Correlation Coefficient";
                        layout=:param => (
                            x -> LaTeXString(
                                Plots.pretty(
                                    Symbol(replace(x, r"^params.alg." => "")),
                                ),
                            )
                        ),
                        color=:fires =>
                            sorter([
                                "Neither",
                                "Lower Bound",
                                "Upper Bound",
                                "Both",
                            ]) => "Which sentinels fire?",
                        # color=:fires => "Which sentinels fire?",
                    ) *
                    visual(BarPlot) *
                    mapping(;)
                )
            fig = draw(
                layers;
                facet=(; linkxaxes=:none),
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

if !isinteractive()
    reload = "--reload" ∈ ARGS
    analyse(; reload)
end
