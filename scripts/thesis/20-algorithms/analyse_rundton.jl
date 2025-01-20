using Accessors
using AlgebraOfGraphics
using CairoMakie
using Combinatorics
using DataFrames
using DataFramesMeta
using Dictionaries
using DrWatson
using KittyTerminalImages
using LaTeXStrings
using MLFlowUtils
using ProgressMeter
using Serialization
using StatsBase

using RunRSLBench.Plots

const AOG = AlgebraOfGraphics

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    return serialize(filename, nt)
end

function analyse(; plots=true)
    @warn "Must fix not counting default rule in K"
    urlmlf = if gethostname() == "anaxagoras"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    expname = "rundton"
    # jobid = "644959" # too short, a single config per
    # jobid = "645566" # still running 2024-11-26 15:14
    # jobid = "645620"
    # jobid = "646832" # (Sklearn) DTs and XCSF and only 32 configs but some got OOM
    # jobid = "647439" # DTs and XCSF and only 32 configs with more RAM to not OOM
    jobid = "648503" # DTs, XCSF, SupRB, 16 configs

    fpath = datadir(
        "sims_pro",
        "analyse_rundton",
        savename("mlfrunsdf", (; jobid), "jls"),
    )
    (; mlfruns, df) = if isfile(fpath)
        @info "Deserializing existing DataFrame …"
        deserialize(fpath)
    else
        @info "Serialized DataFrame not found, loading afresh from MLflow …"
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

    # counts = countmap(df.var"params.sha_condset")
    # alltags = (@optic _.data.tags).(mlfruns)
    # alltagnames = [get.(ts, "key", nothing) for ts in alltags]
    # uniquetagnames = unique(reduce(vcat, alltagnames))
    # propertynames.((@optic _.data.params).(mlfruns))
    # keys.((@optic _.data.params).(mlfruns))
    # unique(reduce(vcat, keys.((@optic _.data.params).(mlfruns))))

    # Print some quick statistics how much data we have so far.
    ndatasets_started = length(unique(df.var"params.dgp.sha_condset"))
    ndatasets_total = 200
    m = 4
    ntrain = 3
    nrep = 3
    nrunsper = 2^m * ntrain * nrep
    compl_started =
        round(nrow(df) / (nrunsper * ndatasets_started) * 100; digits=2)
    compl_total =
        round(nrow(df) / (nrunsper * ndatasets_total) * 100; digits=2)
    @info "For the $ndatasets_started datasets that runs already started for, " *
          "we're at $compl_started %."
    @info "For the total $ndatasets_total datasets, we're at $compl_total %."

    # TODO Becomes unnecessary when we have the `idxconfig` column
    # Compile a list of the parameter names in order to group by
    # parametrization.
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
    return DataFrame(response["metrics"])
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
