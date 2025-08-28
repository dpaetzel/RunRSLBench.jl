using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings
using PlotUtils

using StatsBase

using RunRSLBench.Experiments
using RunRSLBench.HPO
using RunRSLBench.Plots
using RunRSLBench.Utils

function doit(; reload=false)
    urlmlf = if gethostname() == "anaxagoras" || gethostname() == "sokrates"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    (; mlfruns, df) = loadorfetchfilter(
        mlf,
        "prestudy",
        "attributes.status = \"FINISHED\" AND tags.status = \"loghistory\"";
        reload,
    )

    # Fix types. Unlikely to yield strange things but always check, e.g. by
    # `show(stdout, "text/plain", describe(df))`!
    mapcols!(MLFlowUtils.parseth, df)

    # For more straightforward grids in AOG plots. Don't need it rn.
    add_dgpidx!(df)

    # Sometimes Future Me may need to revert stuff in interactive sessions and
    # then he'll be happy that I did that.
    _df = deepcopy(df)

    addhpoobj!(df)

    # Objective vs n_iter/early stopping globally. Each diagram looks at one
    # DGP. Each triple of connected, same color, same marker dots are three
    # repetitions performed on the same training dataset.
    for variant in unique(df.var"params.variant")
        let df = @rsubset df $"params.variant" == variant
            layers =
                AOG.data(df) *
                AOG.mapping(
                    "metrics.alg.internal.n_iter",
                    "objective";
                    # color="params.run.seedtrain",
                    # col="params.dgp.DX" => AOG.nonnumeric,
                    # row="params.dgp.K" => AOG.nonnumeric,
                    layout=("params.dgp.DX", "params.dgp.K", "idx_dgp") =>
                        ((d, k, i) -> "DGP $d.$k.$i"),
                    # group=("params.idxconfig", "params.run.seedtrain") =>
                    #     ((i, s) -> "$i.$s"),
                    color=("params.idxconfig", "params.run.seedtrain") =>
                        ((i, s) -> "$i.$s"),
                    marker=("params.idxconfig", "params.run.seedtrain") =>
                        ((i, s) -> "$i.$s"),
                ) *
                # (AOG.visual(Scatter) + AOG.linear())
                # AOG.visual(ScatterLines; marker='+')
                AOG.visual(ScatterLines)
            # + AOG.smooth()
            fig = AOG.draw(
                layers;
                facet=(; linkyaxes=:none),
                axis=(; width=100, height=100),
                figure=(; title="$variant"),
                legend=(; show=false),
            )
            display(fig)
            println()
        end
    end

    # Somehow go over all triples of 3 reps and look at objective values
    # and other metrics.

    # I need to look at the 16 confs and their objs.

    Main.@infiltrate
    error("Infiltrated")

    return nothing
end

"""
    gini_mean_difference(x::AbstractVector{<:Real}) -> Float64

Compute the Gini mean difference (GMD) of `x`, defined as

    GMD = (2 / (n*(n-1))) * ∑_{i<j} |x_i - x_j|

This implementation uses the O(n log n) identity with the sorted values y₍ᵢ₎:

    ∑_{i<j} |x_i - x_j| = ∑_{i=1}^n (2i - n - 1) * y₍ᵢ₎

Notes
- Requires at least two (non-missing) observations.
- Works with any `Real` element type; returns a floating-point value.

# Examples
julia> gini_mean_difference([1,2,3])
1.3333333333333333

julia> gini_mean_difference([1.0, 2.0, missing, 4.0])
2.0

# Refs

Yitzhaki, S. (2003). Gini’s Mean Difference: A Superior Measure of Variability
for Non-Normal Distributions. Metron, 61(2), 285–316.
"""
function gini_mean_difference(x::AbstractVector{<:Real})
    n = length(x)
    n >= 2 || throw(ArgumentError("need at least two observations"))
    # Work in floating point for a stable return type; sort a copy to avoid mutating `x`
    y = sort!(float.(collect(x)))
    s = zero(eltype(y))
    @inbounds @simd for i in 1:n
        s += (2 * i - n - 1) * y[i]
    end
    return (2.0 / (n * (n - 1))) * s
end

function gmd_per_metric(df)
    @warn "This analysis is probably not that useful, see below error msg"
    keep = [
        "params.dgp.DX",
        "params.dgp.K",
        "idx_dgp",
        "params.dgp.sha_condset",
        "params.dgp.seeddgp",
        "params.idxconfig",
        "params.run.seedtrain",
    ]
    for variant in unique(df.var"params.variant")
        let df = @chain df begin
                @rsubset $"params.variant" == variant
                @rsubset $"params.study.nreps" == 3
                @groupby keep
                combine(_) do sdf
                    # These are the names that vary. I used this for a quick
                    # sanity check. Run metadata, `params.run.idx_rep` and
                    # `metrics.*` should be the only things in `namesvary`.
                    namesvary = filter(names(sdf)) do name
                        if all(ismissing.(sdf[:, name]))
                            return false
                        elseif all("NaN" .== sdf[:, name])
                            return false
                        elseif eltype(sdf[:, name]) <: Real &&
                               all(isnan.(sdf[:, name]))
                            return false
                        else
                            return !all(
                                sdf[:, name] .==
                                Ref(first(skipmissing(sdf[:, name]))),
                            )
                        end
                    end
                    sort!(namesvary)

                    # metrics = filter(names(sdf)) do name
                    #     # Filter for metrics.
                    #     if occursin(r"^metrics\..*", name) || name == "objective"
                    #         # Do not use any metric that has missing values
                    #         # (*should* be only all(ismissing.(…))) but u never
                    #         # know.
                    #         return !any(ismissing.(sdf[:, name]))
                    #     else
                    #         return false
                    #     end
                    # end
                    # Let's rather hardcode metrics (no need to compare all
                    # those quantiles and also some of them do not exist for all
                    # rows due to different eval schemes (nreps/ndatasets)
                    # used).
                    metrics = [
                        :objective,
                        Symbol("metrics.absolute_error.mean.holdout_mean"),
                        Symbol(
                            "metrics.absolute_error.mean.holdout_mean.scaled",
                        ),
                        Symbol("metrics.alg.internal.n_iter"),
                        # Symbol("metrics.alg.nrules") equal to nrules_incldefault,
                        Symbol("metrics.convscore"),
                        Symbol("metrics.dissimilarity"),
                        Symbol("metrics.nrules_incldefault"),
                        Symbol("metrics.nrules_incldefault.scaled"),
                        Symbol("metrics.nrules_nondefault"),
                        Symbol("metrics.alg.internal.n_eval"),
                    ]

                    # This next part is a somewhat weird form of another
                    # groupby/combine essentially. I cannot use `combine`
                    # because I do not want to have to specify each column that
                    # is put through `gini_mean_difference` explicitly.

                    # Drop columns that are fill(missing, …).
                    dfnew = select(sdf, Cols(metrics))
                    select!(
                        dfnew,
                        [
                            k for (k, v) in pairs(eachcol(dfnew)) if
                            !all(ismissing, v)
                        ],
                    )
                    mapcols!(disallowmissing, dfnew)
                    mapcols!(gini_mean_difference, dfnew)

                    # Add those back in.
                    for name in keep
                        dfnew[!, name] .= unique(sdf[:, name])
                    end

                    return dfnew
                end

                # Now rescale per problem by dividing by the MAD of the 16
                # configs used.
                #
                # Reduce over idxconfig to get the MADs.
                @groupby keep
                combine(_) do sdf
                    # Get rid of these to be able to mapcols!.
                    mads = @select sdf Not(keep, "params.idxconfig")
                    # Use mapcols! once more to avoid spec'ing all columns names
                    # manually.
                    mapcols!(mad, mads)

                    for name in names(mads)
                        # Add a small number to avoid div by 0.
                        sdf[:, name] ./= mads[:, name] .+ 1e-12
                    end

                    return sdf
                end # combine
            end # let … = @chain
            error(
                "I stopped here. I'm not sure this analyses really " *
                "helps me a lot because I'm actually interested in best " *
                "config flips and not just variance …",
            )

            layers =
                AOG.data(df) *
                AOG.mapping(
                    "metrics.alg.internal.n_iter",
                    "objective";
                    # color="params.run.seedtrain",
                    # col="params.dgp.DX" => AOG.nonnumeric,
                    # row="params.dgp.K" => AOG.nonnumeric,
                    layout=("params.dgp.DX", "params.dgp.K", "idx_dgp") =>
                        ((d, k, i) -> "DGP $d.$k.$i"),
                    # group=("params.idxconfig", "params.run.seedtrain") =>
                    #     ((i, s) -> "$i.$s"),
                    # color=("params.idxconfig", "params.run.seedtrain") =>
                    #     ((i, s) -> "$i.$s"),
                    # marker=("params.idxconfig", "params.run.seedtrain") =>
                    #     ((i, s) -> "$i.$s"),
                    color=("params.idxconfig") => (i -> "$i"),
                ) *
                # (AOG.visual(Scatter) + AOG.linear())
                # AOG.visual(ScatterLines; marker='+')
                AOG.visual(ScatterLines)
            # AOG.visual(Scatter)
            # + AOG.smooth()
            fig = AOG.draw(
                layers;
                facet=(; linkyaxes=:none),
                axis=(; width=100, height=100, xscale=log),
                figure=(; title="$variant"),
                legend=(; show=false),
            )
            display(fig)
            println()
        end
    end
end
