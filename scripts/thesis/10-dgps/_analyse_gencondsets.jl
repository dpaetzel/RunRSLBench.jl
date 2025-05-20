using AlgebraOfGraphics
using CSV
using CairoMakie
using ColorSchemes
using Dates
using Distributions
using KittyTerminalImages
using KittyTerminalImages
using LaTeXStrings
using LaTeXStrings
using Logging
using Makie.GeometryBasics
using ProgressMeter
using Random
using ScientificTypes
using Serialization
using Statistics
using StatsBase
using Tables

const AOG = AlgebraOfGraphics

# Required for deserialization.
using RSLModels.Intervals

using RunRSLBench.Experiments
using RunRSLBench.KNNDensities
using RunRSLBench.Plots

include("_gencondsetscriterion.jl")

"""
Returns `i` if `bounds[i] <= x < bounds[i+1]`.

Assumes that `x` lies in at least one of the intervals (can be ensured by having
`bounds_data[begin] == -Inf` and `bounds_data[end] == Inf`).

Assumes that bounds has an integer index.
"""
function range_index(x, bounds)
    for i in 1:(length(bounds) - 1)
        if bounds[i] <= x < bounds[i + 1]
            return i
        end
    end
    return nothing
end

"""
Assumes that `df` is sensible (e.g. already homogeneous wrt `DX`,
`rate_coverage_min`, `K`). Apply this to a suitable `SubDataFrame`.

# Arguments

- `includelow::Bool=true`: Whether to also sample from the quantile range `[0,
  innerqbounds[begin]]`.
- `includehigh::Bool=true`: Whether to also sample from the quantile range
  `[innerqbounds[end], 1]`.

# Example

```julia
julia> mydf = DataFrame(; a=rand(Random.Xoshiro(30), 100));
julia> sample_quantiles(Random.Xoshiro(31), mydf, :a)
5×1 DataFrame
 Row │ a
     │ Float64
─────┼───────────
   1 │ 0.0380939
   2 │ 0.147836
   3 │ 0.282581
   4 │ 0.29831
   5 │ 0.480615
julia> sample_quantiles(Random.Xoshiro(31), mydf, :a; nsample=6, includehigh=true)
6×1 DataFrame
 Row │ a
     │ Float64
─────┼───────────
   1 │ 0.0380939
   2 │ 0.121272
   3 │ 0.272403
   4 │ 0.316045
   5 │ 0.420137
   6 │ 0.650049
```
"""
function sample_quantiles(
    rng,
    df,
    column;
    nsample=5,
    innerqbounds=[0.1, 0.2, 0.3, 0.4, 0.5],
    includelow=true,
    includehigh=false,
)
    if nrow(df) <= nsample
        return df
    end

    if any(isnan.(df[:, column]))
        @warn "Sampling uniformly at random b/c there are NaNs in $column"
        return DataFrame(sample(rng, eachrow(df), nsample; replace=false))
    end

    # If neither `includelow` nor `includehigh`, there are only
    # `length(innerqbounds) - 1` ranges from which to sample. The number of
    # ranges increases by one for each of `includelow` and `includehigh`.
    nqranges = length(innerqbounds) - 1 + Int(includelow) + Int(includehigh)

    # These are the inner bounds in data space. The intervals/ranges are `[-Inf,
    # bounds_data[1]), [bounds_data[1], bounds_data[2]), …, [bounds_data[end],
    # Inf)`.
    bounds_data = quantile.(Ref(df[:, column]), innerqbounds)
    if includelow
        prepend!(bounds_data, -Inf)
    end
    if includehigh
        append!(bounds_data, Inf)
    end

    df_ = @chain df begin
        # Create a column holding the index of the quantile. Note that some
        # values may be nothing and this indicates that these values are never
        # sampled because they are not contained in any of the desired quantile
        # ranges.
        @transform :idx_quantile = range_index.($column, Ref(bounds_data))
    end

    # Create a sampling schedule.
    #
    # The indices of quantile ranges to be sampled from that contain at least
    # one value.
    idxs_nonempty_qrange = filter(!isnothing, unique(df_[:, :idx_quantile]))
    n_nonempty_qranges = length(idxs_nonempty_qrange)
    # Create an empty sampling schedule.
    per_qrange = zeros(Int, 1:nqranges)
    # Assign an even amount of sampling to each nonempty quantile range.
    per_qrange[idxs_nonempty_qrange] =
        repeat([div(nsample, n_nonempty_qranges)], n_nonempty_qranges)
    # Check how many more should be sampled.
    unassigned = nsample % n_nonempty_qranges
    if unassigned != 0
        # Sample indices of nonempty quantile ranges for the unassigned ones.
        idx_per_qranges_additional =
            sample(rng, idxs_nonempty_qrange, unassigned; replace=false)
        per_qrange[idx_per_qranges_additional] .+= 1
    end

    df__ = @chain df_ begin
        # Don't sample from the set of data not lying within any of the
        # quantiles to sample from (this data is marked by an :idx_quantile
        # of `nothing` by `range_index`, see abvove).
        @subset .!isnothing.(:idx_quantile)
        @groupby :idx_quantile
        combine(_) do sdf
            n = per_qrange[first(sdf.idx_quantile)]
            return sample(rng, eachrow(sdf), n; replace=false)
        end
    end

    # Ugly af but no time to make this nicer rn.
    df__ = @chain DataFrame(df__.x1) begin
        @orderby :idx_quantile
        @select Not(:idx_quantile)
    end

    return df__
end

function _analyse_boxes(jobidpilot, jobidfinal; Ks=[1, 2, 4, 9, 20])
    set_mytheme!()

    # Note that the same data is read several times here. This is due to
    # originally developing each part in isolation. Right now I don't care
    # enough to fix this.

    df = Experiments.readgencondsets(jobidpilot; endings=[".csv", ".csv.part"])
    boxperc = 95
    dfbox = Experiments.boxes(jobidpilot; region=boxperc / 100)
    configpilot = TOML.parsefile(path_gencondsets(jobidpilot) * "/meta.toml")
    @info "Loaded pilot sample from JobID=$jobidpilot that was " *
          "started at $(configpilot["date"])"

    dfboxed =
        Experiments.readgencondsets(jobidfinal; endings=[".csv", ".csv.part"])
    configfinal = TOML.parsefile(path_gencondsets(jobidfinal) * "/meta.toml")
    @info "Loaded final sample from JobID=$jobidfinal that was " *
          "started at $(configfinal["date"])"

    colors = Makie.wong_colors()
    DXs = sort(unique(dfbox.DX))
    rcms = sort(unique(dfbox.rate_coverage_min))

    for param in [:mean_beta, :rate_var_beta]
        for mode in [:pilot, :pilotranges, :all]
            fig = Figure(; size=(200 * length(DXs), 200 * length(rcms)))
            for (idx_DX, DX) in enumerate(DXs)
                for (idx_rcm, rcm) in enumerate(rcms)
                    ax = Axis(fig[idx_rcm, idx_DX])
                    let dfbox = (@chain dfbox begin
                            @subset :DX .== DX .&& :rate_coverage_min .== rcm
                            @orderby :K
                        end),
                        df = (@chain df begin
                            @subset :DX .== DX .&& :rate_coverage_min .== rcm
                            @orderby :K
                        end),
                        dfboxed = (@chain dfboxed begin
                            @subset :DX .== DX .&& :rate_coverage_min .== rcm
                            @orderby :K
                        end)

                        if mode == :pilot
                            knndensity!(
                                ax,
                                df.K,
                                df[:, param];
                                marker='-',
                                markersize=(12, 5),
                                label="Unboxed pilot samples" =>
                                    (; markersize=20, alpha=1.0),
                                # densitytransform=densities -> log.(densities),
                                # Improve visibility of density differences.
                                densitytransform=densities ->
                                    densities .^ (1 / 3),
                            )
                            # Otherwise plot pilot samples as they are.
                        else
                            scatter!(
                                ax,
                                # Unimodal scatter.
                                df.K .+ randn(length(df.K)) ./ 6,
                                # Bimodal scatter.
                                # df.K .+
                                # 0.25 .* (-1) .^ (rand(Bool, length(df.K))) .+
                                # randn(length(df.K)) ./ 30,
                                df[:, param];
                                alpha=mode == :all ? 0.3 : 1.0,
                                marker='.',
                                color=colors[2],
                                label="Unboxed pilot samples" =>
                                    (; markersize=20, alpha=1.0),
                            )
                        end

                        # Ranges/boxes.
                        if mode == :pilotranges
                            # `rangebars` where too difficult to read.
                            scatter!(
                                ax,
                                dfbox.K,
                                dfbox[:, "l" * string(param)];
                                color=colors[1],
                                marker=:utriangle,
                                markersize=5,
                                label=L"Lower Bound (%$boxperc %, $\frac{1}{\sqrt{n}}$ padding)" =>
                                    (; markersize=15, alpha=1.0),
                            )
                            scatter!(
                                ax,
                                dfbox.K,
                                dfbox[:, "u" * string(param)];
                                color=colors[1],
                                marker=:dtriangle,
                                markersize=5,
                                label=L"Upper Bound (%$boxperc %, $\frac{1}{\sqrt{n}}$ padding)" =>
                                    (; markersize=15, alpha=1.0),
                            )
                            lines!(
                                ax,
                                dfbox.K,
                                dfbox[:, "l" * string(param)];
                                color=colors[1],
                                alpha=0.5,
                            )
                            lines!(
                                ax,
                                dfbox.K,
                                dfbox[:, "u" * string(param)];
                                color=colors[1],
                                alpha=0.5,
                            )
                        end
                        if mode == :all
                            let dfbox = @subset dfbox :K .∈ Ref(Ks)
                                rangebars!(
                                    ax,
                                    dfbox.K,
                                    dfbox[:, "l" * string(param)],
                                    dfbox[:, "u" * string(param)];
                                    whiskerwidth=4,
                                    linewidth=1,
                                    color=colors[1],
                                    label=L"Box (%$boxperc %, $2/\sqrt{n}$ padding)" =>
                                        (; markersize=15, alpha=1.0),
                                )
                            end
                        end

                        if mode == :all
                            scatter!(
                                ax,
                                dfboxed.K,
                                dfboxed[:, param];
                                alpha=0.3,
                                marker='-',
                                markersize=(12, 5),
                                color=colors[3],
                                # Override legend marker size.
                                label="Boxed final samples" =>
                                    (; markersize=20, alpha=1.0),
                            )
                        end
                    end
                end
                Label(fig[0, idx_DX], prettyval(:DX)(DX); tellwidth=false)
            end
            for (idx_rcm, rcm) in enumerate(rcms)
                Label(
                    fig[idx_rcm, length(unique(dfbox.DX)) + 1],
                    prettyval(:rate_coverage_min)(rcm);
                    tellheight=false,
                    rotation=-pi / 2,
                )
                # Only link axes in pilot because otherwise the intervals aren't
                # visible as well.
                if mode == :pilot
                    linkyaxes!(
                        filter(
                            c -> typeof(c) == Axis,
                            contents(fig[idx_rcm, :]),
                        )...,
                    )
                end
            end
            content(fig[end, 1]).xlabel = pretty(:K)
            if param == :mean_beta
                content(fig[end, 1]).ylabel = L"\mu_s"
            elseif param == :rate_var_beta
                content(fig[end, 1]).ylabel = L"\sigma^2_s"
            end

            if mode == :all
                Legend(
                    fig[end + 1, :],
                    content(fig[1, 1]);
                    orientation=:horizontal,
                )
            end

            display(fig)
            println()

            safesave(
                plotsdir(
                    "boxes",
                    savename(
                        (; mode, param, jobidpilot, jobidfinal, boxperc),
                        "pdf",
                    ),
                ),
                fig,
            )
        end
    end

    return nothing
end

"""
Analyse data generated by `gencondsets.jl` with Slurm JobID `jobid` for the grid
of `K` values given by `Ks`. Then subsample that data to create a set of
condsets which can then in the next step be extended to a set of learning tasks.

# Arguments

- `seed::Int`: RNG seed for used for subsampling.
- `plots::Bool`: Whether to generate plots. Not generating plots saves time.
"""
function _analyse_gencondsets(jobid, Ks=[1, 2, 4, 9, 20]; seed=1, plots=true)
    set_mytheme!()
    rng = Random.Xoshiro(seed)

    @show jobid
    @show path_gencondsets(jobid)
    df = Experiments.readgencondsets(jobid; dropcensored=true, verbosity=1000)

    @info "Loaded a sample of the joint distribution of (K, spread_min, " *
          "alpha_s, beta_s). Sample has size $(nrow(df))."

    @info "Adding helpful columns …"
    # @transform! df :mean_spread =
    #     :spread_min .+ :mean_beta .* (0.5f0 .- :spread_min)

    if plots
        @info "Plotting for each combination of `DX` and `rate_coverage_min` in " *
              "the sample the distribution over `K` …"
        df_counts = @chain df begin
            @by [:DX, :rate_coverage_min, :K] begin
                :count = nrow(AsTable(All()))
            end
            @orderby :K
        end
        fig = Figure()
        draw!(
            fig[1, 1],
            data(df_counts) *
            mapping(;
                col=:DX => prettyval(:DX),
                row=:rate_coverage_min => prettyval(:rate_coverage_min),
            ) *
            mapping(:K, :count => log10) *
            visual(BarPlot);
            axis=(;
                ylabel="Count",
                yticks=(log10.(10 .^ (1:4)), string.(10 .^ (1:4))),
                xlabel=pretty(:K),
                xticks=[1, 10, 20, 30, 40],
            ),
        )
        safesave(
            plotsdir(
                "analyse_gencondsets",
                savename("FrequencyK", (; jobid), "pdf"),
            ),
            fig,
        )
        display(fig)
        println()
    end

    if plots
        @info "Plotting for each combination of `DX` and `rate_coverage_min` " *
              "in the sample the connection between `K`, `mean_spread` and " *
              "`rate_var_spread` …"
        # Only use 20 data points per K.
        let df_evenly =
                combine(@groupby df [:DX, :rate_coverage_min, :K]) do sdf
                    return DataFrame(
                        sample(
                            eachrow(sdf),
                            min(20, nrow(sdf));
                            replace=false,
                        ),
                    )
                end
            fig = draw(
                data(df_evenly) *
                mapping(;
                    col=:DX => prettyval(:DX),
                    row=:rate_coverage_min =>
                        prettyval(:rate_coverage_min),
                    color=:K => pretty(:K),
                ) *
                mapping(
                    :mean_beta => pretty(:mean_beta),
                    :rate_var_beta => pretty(:rate_var_beta),
                ) *
                visual(Scatter; marker='+');
                axis=(;
                    xticks=[0, 0.5, 1],
                    xminorticks=[0.25, 0.75],
                    xgridvisible=true,
                    xminorgridvisible=true,
                ),
            )
            safesave(
                plotsdir(
                    "analyse_gencondsets",
                    savename(
                        "ScatterMeanSpreadRateVarBetaK",
                        (; jobid),
                        "pdf",
                    ),
                ),
                fig,
            )
            display(fig)
            println()
        end

        let df_evenly =
                combine(@groupby df [:DX, :rate_coverage_min, :K]) do sdf
                    return DataFrame(
                        sample(
                            eachrow(sdf),
                            min(20, nrow(sdf));
                            replace=false,
                        ),
                    )
                end
            fig = Figure()
            Plots.gridit(
                fig,
                df_evenly;
                axis=(;
                    xticks=[0, 0.5, 1.0],
                    xminorticks=[0.25, 0.75],
                    xgridvisible=true,
                    xminorgridvisible=true,
                    xautolimitmargin=(0.1, 0.1),
                ),
                linkyaxes=:row,
                xlabel=pretty(:mean_beta),
                ylabel=pretty(:rate_var_beta),
            ) do ax, sdf
                return scatter!(
                    ax,
                    sdf.mean_beta,
                    sdf.rate_var_beta;
                    color=sdf.K,
                    marker='+',
                )
            end
            display(fig)
            println()
        end
    end

    Main.@infiltrate
    error("Infiltrated")

    @info "Restricting sample to `K`s of interest …"
    df_sel = @subset df :K .∈ Ref(Ks)
    @info "$(nrow(df_sel)) points remain in total."

    if false
        quantiles = [0.1, 0.2, 0.3, 0.4, 0.5]
        # Analyse how uncertain we are about the quantiles.
        fig = Figure()
        for (idx_DX, DX) in enumerate(sort(unique(df_sel.DX)))
            for (idx_rcm, rcm) in
                enumerate(sort(unique(df_sel.rate_coverage_min)))
                df_sel_ = @subset df_sel :K .== 20 .&&
                               :DX .== DX .&&
                               :rate_coverage_min .== rcm

                bs = bootstrap(
                    df_sel_.rate_overlap,
                    BasicSampling(10000),
                ) do bsample
                    return quantile.(Ref(bsample), quantiles)
                end
                ci = confint(bs, BCaConfInt(0.95))

                ax = Axis(
                    fig[idx_rcm, idx_DX];
                    xlabel=if idx_rcm == 2 && idx_DX == 1
                        "Bin Index"
                    else
                        ""
                    end,
                    ylabel=if idx_rcm == 2 && idx_DX == 1
                        "Overlap"
                    else
                        ""
                    end,
                    title=if idx_rcm == 1
                        prettyval(:DX)(DX)
                    else
                        ""
                    end,
                    xticks=(1:length(quantiles), string.(quantiles)),
                    # xticks=[],
                )
                # idx = (1:(length(ci)))
                idx = quantiles
                est = [ci[1] for ci in ci]
                low = [ci[2] for ci in ci]
                high = [ci[3] for ci in ci]
                errs = (est .- low, high .- est)
                # errorbars!(ax, idx, est, errs...; whiskerwidth=10)
                # scatter!(ax, idx, est; markersize=8, color=:black)
                errorbars!(
                    ax,
                    est,
                    idx,
                    errs...;
                    whiskerwidth=10,
                    direction=:x,
                )
                scatter!(ax, est, idx; markersize=8, color=:black)
                ecdfplot!(ax, df_sel_.rate_overlap)
            end
        end

        display(fig)
        println()

        Main.@infiltrate
        error("Infiltrated")
    end

    if plots
        @info "Plotting for each combination of `DX` and `rate_coverage_min` in the " *
              "sample the number of samples we have for each `K` of interest …"
        df_sel_counts = @chain df_sel begin
            @by [:DX, :rate_coverage_min, :K] begin
                :count = nrow(AsTable(All()))
            end
            @orderby :K
        end
        fig = Figure(; size=(600, 400))
        draw!(
            fig[1, 1],
            data(df_sel_counts) *
            mapping(;
                col=:DX => prettyval(:DX),
                row=:rate_coverage_min => prettyval(:rate_coverage_min),
            ) *
            mapping(:K => string, :count => log10) *
            visual(BarPlot);
            axis=(;
                ylabel="Count",
                yticks=(log10.(10 .^ (1:4)), string.(10 .^ (1:4))),
                xlabel=pretty(:K),
            ),
        )
        safesave(
            plotsdir(
                "analyse_gencondsets",
                savename("FrequencyKSel", (; jobid), "pdf"),
            ),
            fig,
        )
        display(fig)
        println()
    end

    if plots
        @info "Plotting for each combination of `DX`, `K` and " *
              "`rate_coverage_min` distribution statistics of overlap"
        fig = draw(
            # Overlap for condition sets of size 1 is always 0.
            data(@subset df_sel :K .> 1) *
            mapping(;
                col=:DX => prettyval(:DX),
                row=:rate_coverage_min => prettyval(:rate_coverage_min),
            ) *
            mapping(:K => string, :rate_overlap) *
            visual(BoxPlot; whiskerwidth=0.5, marker='+');
            axis=(; ylabel=pretty(:rate_overlap), xlabel=pretty(:K)),
        )
        safesave(
            plotsdir(
                "analyse_gencondsets",
                savename("BoxPlotRateOverlap", (; jobid), "pdf"),
            ),
            fig,
        )
        display(fig)
        println()
    end

    if plots
        @info "Plotting for each combination of `DX`, `K` and " *
              "`rate_coverage_min` the joint distribution of overlap and spread " *
              "distribution mean"
        fig = draw(
            # Overlap for condition sets of size 1 is always 0.
            data(@subset df_sel :K .> 1) *
            mapping(;
                col=:DX => prettyval(:DX),
                row=:rate_coverage_min => prettyval(:rate_coverage_min),
            ) *
            mapping(:mean_spread, :rate_overlap) *
            # TODO Consider to give rng to this
            visual(KNNDensity; marker='+', kfactor=2);
            axis=(;
                ylabel=pretty(:rate_overlap),
                xlabel=pretty(:mean_spread),
                xticks=[0.25, 0.5],
            ),
        )
        safesave(
            plotsdir(
                "analyse_gencondsets",
                savename("KNNDensityMeanSpreadRateOverlap", (; jobid), "pdf"),
            ),
            fig,
        )
        @info "Note that the 0 overlap stuff is almost fully explained by K = 2 cases."
        display(fig)
        println()
    end

    if plots
        @info "Plotting for each combination of `DX`, `K` and " *
              "`rate_coverage_min` the joint distribution of overlap and spread " *
              "distribution mean"
        # Overlap for condition sets of size 1 is always 0.
        df_sel_Kgt1 = @subset df_sel :K .> 1
        fig = Figure()
        axs = draw!(
            fig[1, 1],
            # Only plot a fraction of the points.
            # TODO Consider to fix rng here
            data(df_sel_Kgt1[rand(Bernoulli(0.2), nrow(df_sel_Kgt1)), :]) *
            mapping(;
                col=:DX => prettyval(:DX),
                row=:rate_coverage_min => prettyval(:rate_coverage_min),
            ) *
            mapping(
                :mean_spread,
                :rate_overlap;
                color=:K => prettyval(:K) => "",
                marker=:K => prettyval(:K) => "",
            ) *
            visual(Scatter; markersize=10),
            scales(; Marker=(; palette=['×', '▫', '+', '▵']));
            axis=(;
                ylabel=pretty(:rate_overlap),
                xlabel=pretty(:mean_spread),
                xticks=[0.25, 0.5],
            ),
        )
        # titlevisible=false is ignored, we map :K => prettyval(:K) => "" above
        # to get rid of the superfluous legend title.
        legend!(fig[2, 1], axs; orientation=:horizontal)
        safesave(
            plotsdir(
                "analyse_gencondsets",
                savename("ScatterMeanSpreadRateOverlap", (; jobid), "pdf"),
            ),
            fig,
        )
        @info "Note that the 0 overlap stuff is almost fully explained by K = 2 cases."
        display(fig)
        println()
    end

    @info "Checking whether sampled enough for each combination …"
    error("have to update this after change to sampledenough")
    println(@chain df_sel begin
        @by [:DX, :rate_coverage_min] begin
            :sampledenough = sampledenough(DataFrame(AsTable(All())))
        end
    end)

    df_sel_final = DataFrame()
    for i in 1:10
        @info "Drawing $i'th condition sets …"
        nsample = 5
        df_sel_final = @chain df_sel begin
            @groupby [:DX, :rate_coverage_min, :K]
            combine(_) do sdf
                return sample_quantiles(
                    rng,
                    sdf,
                    :rate_overlap;
                    nsample=nsample,
                    innerqbounds=if first(sdf.K) == 1
                        # [0.49 / nsample]
                        [0.5 / nsample]
                    else
                        # LinRange(0.49 / nsample, 0.49, nsample)
                        LinRange(0.5 / nsample, 0.5, nsample)
                    end,
                    # Do sample from the [0, 0.1] quantile range.
                    includelow=true,
                    # Do not sample from the [0.5, 1] quantile range.
                    includehigh=false,
                )
            end
        end

        @assert nrow(df_sel_final) ==
                length(unique(df_sel.DX)) *
                length(unique(df_sel.rate_coverage_min)) *
                length(unique(df_sel.K)) *
                nsample

        if plots
            @info "Plotting $i'th selected condition sets' overlap and mean volumes …"
            fig = Figure()
            axs = draw!(
                fig[1, 1],
                # Overlap for condition sets of size 1 is always 0.
                data(@subset df_sel_final :K .> 1) *
                mapping(;
                    col=:DX => prettyval(:DX),
                    row=:rate_coverage_min =>
                        prettyval(:rate_coverage_min),
                ) *
                mapping(
                    :volume_mean,
                    :rate_overlap;
                    color=:K => prettyval(:K) => "",
                    marker=:K => prettyval(:K) => "",
                ) *
                visual(Scatter),
                scales(; Marker=(; palette=['×', '▫', '+', '▵']));
                axis=(;
                    xlabel=pretty(:volume_mean),
                    ylabel=pretty(:rate_overlap),
                    limits=((0, 1), (0, 1)),
                    yticks=([0, 0.5, 1], ["0", "", "1"]),
                    xticks=([0, 0.5, 1], ["0", "", "1"]),
                ),
            )
            # titlevisible=false is ignored, we map :K => prettyval(:K) => "" above
            # to get rid of the superfluous legend title.
            legend!(fig[2, 1], axs; orientation=:horizontal)
            safesave(
                plotsdir(
                    "analyse_gencondsets",
                    savename(
                        "ScatterVolumeMeanRateOverlap$i",
                        (; jobid),
                        "pdf",
                    ),
                ),
                fig,
            )
            display(fig)
            println()
        end
    end
    @info "The sets of condition sets differ visually in terms of overlap and mean volume."

    if plots
        @info "Plotting selected condition sets' overlap and mean volumes …"
        fig = Figure()
        axs = draw!(
            fig[1, 1],
            # Overlap for condition sets of size 1 is always 0.
            data(@subset df_sel_final :K .> 1) *
            mapping(;
                col=:DX => prettyval(:DX),
                row=:rate_coverage_min => prettyval(:rate_coverage_min),
            ) *
            mapping(
                :rate_coverage,
                :rate_overlap;
                color=:K => prettyval(:K) => "",
                marker=:K => prettyval(:K) => "",
            ) *
            visual(Scatter),
            scales(; Marker=(; palette=['×', '▫', '+', '▵']));
            axis=(;
                xlabel=pretty(:rate_coverage),
                ylabel=pretty(:rate_overlap),
                limits=((0, 1), (0, 1)),
                yticks=([0, 0.5, 1], ["0", "", "1"]),
                xticks=([0, 0.5, 1], ["0", "", "1"]),
            ),
        )
        # titlevisible=false is ignored, we map :K => prettyval(:K) => "" above
        # to get rid of the superfluous legend title.
        legend!(fig[2, 1], axs; orientation=:horizontal)
        safesave(
            plotsdir(
                "analyse_gencondsets",
                savename("ScatterRateCoverageRateOverlap", (; jobid), "pdf"),
            ),
            fig,
        )
        display(fig)
        println()
    end

    if plots
        @info "Showing examples of two-dimensional condition sets …"
        for (K, rcm) in Iterators.product([4, 9], [0.5f0, 0.8f0])
            df_ = @subset df_sel_final :DX .== 2 .&&
                                 :rate_coverage_min .== rcm .&&
                                 :K .== K

            # TODO Use condsets from below but would need to apply previous filter
            # first
            df_[!, :condset] = @. deserialize(
                path_gencondsets(jobid) * "/condsets/" * df_.sha * ".jls",
            )

            local fig = analyse_condsets(df_)
            safesave(
                plotsdir(
                    "analyse_gencondsets",
                    savename("ConditionSet", (; jobid, K=K, rcm=rcm), "pdf"),
                ),
                fig,
            )
            display(fig)
            println()
        end
    end

    @info "Saving final condset selection to disk …"
    git = gitdescribe()
    safesave(fpath_selection(jobid, seed, git), df_sel_final)
    @info "Wrote final selection DataFrame of $(nrow(df_sel_final)) rows " *
          "to $(fpath_selection(jobid, seed, git)) ."

    @info "Testing whether condsets can be read from disk …"
    cs_ = Experiments.selectedcondsets(jobid; seed=seed, git=git).condset
    @info "Works."

    return git
end

function analyse_condsets(df)
    ncols = 4
    idxs = gridindices(nrow(df); ncolumns=ncols)
    # Ugly af but gets the job done.
    nrows = length(unique(first.(idxs)))
    fig = Figure(;
        size=(200 * ncols, 200 * nrows),
        # To combine strokecolor with linestyle have to define a palette.
        palette=(; linestyle=[:solid, :dash, :dot, :dashdot],),
    )
    for (row, idx) in zip(eachrow(df), idxs)
        condset = row.condset
        ax = Axis(
            fig[idx...];
            limits=((-0.05, 1.05), (-0.05, 1.05)),
            yticks=([0, 0.5, 1], ["0", "", "1"]),
            xticks=([0, 0.5, 1], ["0", "", "1"]),
            title=prettyval(
                :rate_overlap,
                round.(row.rate_overlap, sigdigits=2),
            ),
        )
        for cond in condset
            poly!(
                ax,
                cond;
                color=:transparent,
                strokewidth=2,
                cycle=Cycle([:strokecolor => :color, :linestyle]; covary=true),
            )
        end
    end
    return fig
end
