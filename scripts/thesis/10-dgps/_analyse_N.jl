using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

using Arrow
using DataFrames
using DataFramesMeta
using DrWatson
using LandscapeSimple
using Latexify
using Random
using Printf
using Serialization
using SHA
using StatsBase

using RSLModels.Models
using RSLModels.Intervals

using RunRSLBench.Plots
using RunRSLBench.Experiments

function DrWatson._wsave(filename, fig::Figure, args...; kwargs...)
    return CairoMakie.save(filename, fig)
end

function DrWatson._wsave(filename, str::String, args...; kwargs...)
    open(filename, "w") do io
        return println(io, str)
    end
end

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    @warn "Reconsider to not serialize (this is not future proof!)"
    return serialize(filename, nt)
end

function DrWatson._wsave(filename, df::DataFrame, args...; kwargs...)
    return Arrow.write(filename, df)
end

const fpath =
    datadir("10-dgps", "analyse_N", savename("analyse_N", (;), "jls"))

const fpath_choice_N =
    datadir("10-dgps", "analyse_N", savename("choice_N", (;), "jls"))

fpath_nsamples_per_pattern(factor) = datadir(
    "10-dgps",
    "analyse_N",
    savename("nsamples_per_pattern", (; factor), "arrow"),
)

function simulate(; testonly=false)
    dgps, gitdgps = getdgps(; inclK20=true)
    Nfactorbig = 128
    seedoffset = 100
    seedtestoffset = 1000

    df = DataFrame(;
        DX=[],
        rcm=[],
        K=[],
        seeddgp=[],
        seeddata=[],
        N=[],
        nmatch_unique=[],
    )
    groups = if testonly
        first(groupby(dgps, ["DX", "rate_coverage_min", "K"]), 20)
    else
        groupby(dgps, ["DX", "rate_coverage_min", "K"])
    end
    p = Progress(length(groups))
    combine(groups) do sdf
        DX, rcm, K = first(sdf).DX, first(sdf).rate_coverage_min, first(sdf).K
        @info "DX=$DX\nrcm=$rcm\nK=$K"

        Nbig = 2^DX * Nfactorbig
        @show Nbig
        m = ceil(Int, log2(Nbig))

        # Preallocate these for a small speed bonus. Since we group by `DX`,
        # they have the same size for `eachrow(sdf)`.
        #
        # This is the default for the Matoušek scramble.
        pad = 32
        bitarray = Array{Int,3}(undef, pad, 2^m, DX)
        Xbig = Matrix{Float64}(undef, DX, 2^m)

        for row in eachrow(sdf)
            dgp = row.dgp
            seeddgp = row.seeddgp
            ntrain = 3
            ntest = 3
            # For each config, gen 3 training and 3 test sets (sizes N and 2N).
            seeddata_start = seeddgp + seedoffset
            seeddatas = seeddata_start:(seeddata_start + ntrain - 1)
            # Make sure used seeds do not overlap.
            seeddata_test_start = seeddatas[end] + seedtestoffset
            seeddatas_test =
                seeddata_test_start:(seeddata_test_start + ntest - 1)

            Ns = 2 .^ (1:m)
            cms = Dict(seeddatas .=> Ref(Dict()))
            for seeddata in seeddatas
                # Draw all the data first (i.e. draw `maximum(Ns)` points and then only
                # use the first `N` points in the next step for different `N`).
                sobols!(Random.Xoshiro(seeddata), Xbig, bitarray)

                @showprogress for N in Ns
                    M = elemof(Xbig[:, begin:N], dgp.conditions)
                    nmatch_unique = length(unique(eachrow(M)))
                    push!(
                        df,
                        (DX, rcm, K, seeddgp, seeddata, N, nmatch_unique),
                    )
                end
            end
        end
        next!(p)
        return nothing
    end

    safesave(fpath, (; df, gitdgps, seedoffset, seedtestoffset, Nfactorbig))
    @info "Wrote DataFrame to $fpath ."

    return df
end

function createplots(df=nothing)
    set_mytheme!()

    if isnothing(df)
        df = deserialize(fpath).df
    end

    Nscale = 128
    @transform! df :N = :N ./ Nscale

    Ks = sort(unique(df.K))
    colors = Dict(Ks .=> 1:length(Ks))

    # Columns of the figure correspond to rate_coverage_min.
    rcms = sort(unique(df.rcm))
    cols = Dict(rcms .=> 1:length(rcms))
    # Rows correspond to input space dimensionalities.
    DXs = sort(unique(df.DX))
    rows = Dict(DXs .=> 1:length(DXs))

    let df = (@chain df begin
            # @rsubset :K <= 9
            @by [:DX, :rcm, :K] begin
                :mean = mean(:nmatch_unique)
                # :std = std(:nmatch_unique)
            end
            sort
            unstack(:rcm, :mean)
            @rtransform :ratio = $"0.5" / $"0.8"
            @rtransform :logratio = log2(:ratio)
        end)
        layers =
            AOG.data(df) *
            # AOG.mapping(:DX, :ratio; layout=:K => AOG.nonnumeric) *
            # AOG.mapping(:DX => string, :K => string, :logratio) *
            AOG.mapping(
                :DX => string => pretty(:DX),
                :K => string => pretty(:K),
                :ratio => "Ratio",
            ) *
            AOG.visual(Heatmap)
        # AOG.draw(layers, AOG.scales(; Color=(; colorrange=(0, 1))))
        fig = AOG.draw(
            layers;
            axis=(; width=200, height=200),
            # colorbar=(; limits=(minimum(df.ratio), maximum(df.ratio))),
        )
        ax = content(fig.figure[1, 1])

        for idxdx in 1:4, idxk in 1:5
            dx = [2, 5, 8, 11][idxdx]
            k = [1, 2, 4, 9, 20][idxk]
            # if round(mat[i, j]; digits=2) == 0.0
            #     continue
            # end
            val = only((@rsubset df :DX == dx && :K == k).ratio)
            txtcolor = val < 0.75 ? :white : :black
            label = @sprintf("%.2f", round(val, digits=2))
            text!(
                ax,
                "$label";
                position=(idxdx, idxk),
                # font=:bold,
                color=txtcolor,
                align=(:center, :center),
            )
        end

        resize_to_layout!(fig)
        display(fig)
        println()

        CairoMakie.save("PatternRatioRCM.pdf", fig)
    end
    Main.@infiltrate
    error("Infiltrated")
    # AOG.draw(layers; colorbar=(; limits=(0, 1)))
    # AOG.draw(layers; colorbar=(; limits=(0, 1)))

    currentplot = nothing
    fig = Figure(; size=(800, 200 * length(rows)))
    for row in eachrow(unique(@select df :DX :rcm))
        df_ax = @subset df :DX .== row.DX .&& :rcm .== row.rcm

        figrow = cols[row.rcm]
        # Columns of the figure correspond to input space dimensionalities.
        figcol = rows[row.DX]
        Ns = sort(unique(filter(>=(1), df_ax.N)))
        ax = Axis(
            # fig[figrow, figcol];
            # Make a vertical figure instead.
            fig[figcol, figrow];
            xticks=unique(Ns[[1; (max(1, length(Ns) - 3)):end]]),
            xtickformat=x -> string.(convert.(Int, x)),
            # ytickformat=y -> string.(convert.(Int, y)),
            yscale=log10,
        )
        # colors = Dict()
        # Plot all with a low alpha.
        combine(groupby(df_ax, [:DX, :rcm, :K, :seeddgp, :seeddata])) do sdf
            perm = sortperm(sdf.N)
            row = first(sdf)
            key = "DX=$(row.DX), rcm=$(row.rcm), K=$(row.K)"
            # scatter!(
            #     ax,
            #     sdf.N[perm],
            #     sdf.nmatch_unique[perm];
            #     label=string(key),
            #     color=first(sdf.K),
            #     colorrange=(minimum(df.K), maximum(df.K)),
            #     alpha=0.2,
            # )
            lines!(
                ax,
                sdf.N[perm],
                sdf.nmatch_unique[perm];
                color=colors[first(sdf.K)],
                colorrange=(1, length(colors)),
                colormap=cgrad(:viridis, length(Ks); categorical=true),
                alpha=0.25,
                linestyle=:dash,
            )
            return nothing
        end
        # Plot summary.
        df_ax_summary = combine(
            groupby(df_ax, [:DX, :rcm, :K, :N]),
            :nmatch_unique => mean,
        )
        combine(groupby(df_ax_summary, ["K"])) do sdf
            perm = sortperm(sdf.N)
            row = first(sdf)
            key = "DX=$(row.DX), rcm=$(row.rcm), K=$(row.K)"
            currentplot = scatter!(
                ax,
                sdf.N[perm],
                sdf.nmatch_unique_mean[perm];
                label=string(key),
                color=colors[first(sdf.K)],
                colorrange=(1, length(colors)),
                colormap=cgrad(:viridis, length(Ks); categorical=true),
                marker='+',
                markersize=15,
            )
            lines!(
                ax,
                sdf.N[perm],
                sdf.nmatch_unique_mean[perm];
                color=colors[first(sdf.K)],
                colorrange=(1, length(colors)),
                colormap=cgrad(:viridis, length(Ks); categorical=true),
            )
            return nothing
        end

        # axislegend(ax; position=:lt, unique=true)
    end

    # Add column and row labels.
    # `addedone` is an ugly hack to add to the last column without having to
    # count them during the loop `end+1` adds a column and from then on we can
    # use `end` to refer to the same column.
    addedone = false
    for DX in DXs
        Label(
            fig[rows[DX], addedone ? end : end + 1],
            prettyval(:DX, DX);
            tellheight=false,
            rotation=-pi / 2,
            padding=(-15, 10, 0, 0),
        )
        addedone = true
    end
    for rcm in rcms
        Label(
            fig[0, cols[rcm]],
            prettyval(:rate_coverage_min, rcm);
            tellwidth=false,
        )
    end

    Label(
        fig[end + 1, :],
        L"\textbf{Number of Data Points }$N/%$Nscale$";
        tellwidth=false,
    )
    Label(
        fig[:, begin - 1],
        L"\textbf{Number of Unique Matching Patterns}";
        tellheight=false,
        rotation=pi / 2,
    )
    Colorbar(
        fig[1:(end - 1), end + 1];
        colormap=cgrad(:viridis, length(Ks); categorical=true),
        colorrange=(1, 6),
        ticks=(1.5:5.5),
        tickformat=x -> string.(Ks),
        label=L"\textbf{Number of Conditions} $K$",
    )
    linkyaxes!(contents(fig[(begin + 1):(end - 1), (begin - 1):(end - 2)])...)
    fpath_save = plotsdir("analyse_N", savename("NPatterns", (;), "pdf"))
    safesave(fpath_save, fig)
    display(fig)
    println()

    display(combine(groupby(df, [:DX, :rcm, :K]), :nmatch_unique => maximum))

    for maxK in [20, 10]
        df_N_choice = @chain df begin
            @rsubset :K <= maxK
            @groupby :DX
            @combine :nmatch_unique_maximum = maximum(:nmatch_unique)
            @rtransform :N = ceil(Int, :nmatch_unique_maximum * 5)
            # See Zettel on rough SupRB scaling estimate.
            @transform :runtime_SupRB_h = (10 .+ :N ./ 60) ./ 60
            @select begin
                :DX
                :Nbig = 2 .^ (:DX .+ 7)
                :nmatch_unique_maximum
                :N
            end
        end
        display(df_N_choice)
        println()
        println(latexify(string.(df_N_choice); env=:table))
        fpath_table = datadir("10-dgps", "analyse_N", "NbigN_maxK=$maxK.tex")
        safesave(
            fpath_table,
            String(latexify(string.(df_N_choice); env=:table)),
        )
        @info "Wrote table to $fpath_table ."
        println()

        sha = bytes2hex(SHA.sha256(fpath))
        safesave(fpath_choice_N, (; df_N_choice, sha))
        @info "Wrote DataFrame to $fpath_choice_N ."
    end

    fig = Figure()
    ax = Axis(fig[1, 1]; yscale=log10)
    combine(
        groupby(
            combine(groupby(df, [:DX, :rcm, :K]), :nmatch_unique => maximum),
            [:DX, :rcm],
        ),
    ) do sdf
        scatterlines!(
            ax,
            sdf.K,
            sdf.nmatch_unique_maximum;
            label="DX=$(first(sdf.DX)), rcm=$(first(sdf.rcm))",
        )
        return nothing
    end
    axislegend(ax; position=:lt)
    display(fig)
    println()

    return nothing
end

function understandsampling(idxdgp=20; rng=Random.default_rng(), seeddata=100)
    df_choice_N, _ = deserialize(fpath_choice_N)
    @transform! df_choice_N :Nbig = 2 .^ :DX .* 128

    dgp, dgpmeta = loaddgp(idxdgp)

    DX = dimensions(dgp)
    K = nrules_ndef(dgp)
    rcm = dgpmeta.rate_coverage_min
    @show (DX, rcm, K)

    N = only(@subset df_choice_N :DX .== DX).N
    rng = Random.Xoshiro(seeddata)
    Xbig = Models._sample_Xbig(rng, DX)
    Nbig = size(Xbig, 2)
    @show (N, Nbig)

    M = elemof(Xbig, dgp.conditions)
    # cm = countmap(eachrow(M))
    im = allindexmap(eachrow(M))

    # Transform `Bool` patterns to `Int`s and plot pattern counts.
    cm_int = Dict(evalpoly(2, reverse(k)) => length(v) for (k, v) in pairs(im))

    # Sort patterns counts.
    #
    # Since some Julia version, `collect`ing a `Dict`'s keys and values has them
    # in the same order.
    patterns = collect(keys(im))
    counts = collect(length.(values(im)))
    perm = sortperm(counts)
    counts_sorted = counts[perm]

    # Plot count of each pattern when interpreting Boolean patterns as `Int`s.
    fig = Figure()
    ax = Axis(
        fig[1, 1];
        ylabel="Count",
        xlabel="Matching Patterns Interpreted as Integers",
    )
    barplot!(ax, collect(keys(cm_int)), collect(values(cm_int)))
    Label(fig[0, :], "DX=$DX, K=$K"; tellwidth=false)
    display(fig)
    println()

    # Plot pattern counts ordered by count.
    fig = Figure()
    ax = Axis(
        fig[1, 1];
        ylabel="Count",
        xlabel="Matching Patterns Sorted by Count",
    )
    barplot!(ax, eachindex(counts_sorted), counts_sorted)
    Label(fig[0, :], "DX=$DX, K=$K"; tellwidth=false)
    display(fig)
    println()

    if DX == 2
        fig = Figure()
        ax = Axis(fig[1, 1])
        scatter!(ax, Xbig[1, :], Xbig[2, :])
        for cond in dgp.conditions
            poly!(ax, cond; args_poly_condset...)
        end
        display(fig)
        println()
    end

    # Sample rate per pattern.
    samplerate = N / Nbig

    # Build a sampling plan (i.e. a count of how many times to sample each
    # pattern).
    #
    # `nsample_pattern` and `sample_rate_remainder` have the same ordering as
    # `idxs_pattern`.
    nsamples_pattern = Int[]
    sample_rate_remainder = Float64[]

    for pattern in patterns
        # Number of data points to sample for this pattern.
        nsamples = floor(Int, length(im[pattern]) * samplerate)
        push!(nsamples_pattern, nsamples)

        samplerate_actual = nsamples / length(im[pattern])
        push!(sample_rate_remainder, samplerate - samplerate_actual)
    end

    # Use the largest remainder method to add the remaining data points to the
    # sampling plan (we used floor and thus likely do not have N data points
    # yet).
    #
    # Number of data points missing so far (in addition to Nkeep).
    Nmissing = N - sum(nsamples_pattern)

    # Find the patterns whose actual sample rate deviates the most from
    # `samplerate`.
    idxs = partialsortperm(sample_rate_remainder, 1:Nmissing; rev=true)

    # Allocate one more data point to each of these patterns with the highest
    # deviations from their sample rates.
    nsamples_pattern[idxs] .+= 1
    @assert sum(nsamples_pattern) == N

    # Plot pattern counts ordered by count.
    fig = Figure()
    ax = Axis(
        fig[1, 1];
        ylabel="Count",
        xlabel="Matching Patterns Sorted by Count",
    )
    barplot!(ax, eachindex(counts_sorted), counts_sorted)
    barplot!(ax, eachindex(nsamples_pattern[perm]), nsamples_pattern[perm])
    Label(fig[0, :], "DX=$DX, K=$K"; tellwidth=false)
    display(fig)
    println()

    # Perform the sampling.
    idxs_X = Vector{Int}[]
    for (idx_pattern, pattern) in enumerate(patterns)
        _sample = sample(
            rng,
            im[pattern],
            # `nsamples_pattern` has the same order as `patterns`.
            nsamples_pattern[idx_pattern];
            replace=false,
        )

        # Recall that `im[pattern]` are indices into data points in `Xbig`.
        push!(idxs_X, _sample)
    end

    if DX == 2
        X = Xbig[:, reduce(vcat, idxs_X)]

        # Plot data points.
        fig = Figure()
        ax = Axis(fig[1, 1])
        scatter!(ax, Xbig[1, :], Xbig[2, :])
        scatter!(ax, X[1, :], X[2, :])
        for cond in dgp.conditions
            poly!(ax, cond; args_poly_condset...)
        end
        display(fig)
        println()
    end

    return nothing
end

"""
Like `StatsBase.countmap` but instead of just counting, collect indices.
`Statsbase.indexmap` only returns the first index (and not all of them).
"""
function allindexmap(v)
    d = Dict{eltype(v),Vector{Int}}()
    for (idx, val) in enumerate(v)
        push!(get!(d, val, Int[]), idx)
    end
    return d
end

"""
Simulate drawing inputs for each DGP once for a couple of dataset size factors
and log how often each unique matching pattern is sampled and
"""
function count_nsamples_per_pattern(;
    seeddata=100,
    rng=Random.Xoshiro(seeddata),
    verbose=false,
)
    (; dgps, git_dgps) = getdgps()

    for factor in [1.0, 2.0]
        df = DataFrame()
        @showprogress for (idx, row) in
                          shuffle(collect(enumerate(eachrow(dgps))))
            (; dgp, dgpmeta) = loaddgp(row, git_dgps)

            DX = dimensions(dgp)
            K = nrules_ndef(dgp)
            rcm = dgpmeta.rate_coverage_min
            @info "Loaded DGP with stats:" DX rcm K

            N = round(Int, Models.Ns_precomputed_small[DX] * factor)
            # Note that if this call fails with something like cannot sample
            # more without replacement, it may be due to factor being so large
            # that `factor * N > Nbig`.
            (; Xbig, M, nsamples_pattern, X) = Models._drawinputs(rng, dgp, N)

            nsamples_per_pattern_big = collect(values(countmap(eachrow(M))))

            push!(
                df,
                (;
                    DX,
                    K,
                    rcm,
                    dgpmeta.sha_condset,
                    dgpmeta.seeddgp,
                    factor,
                    nsamples_per_pattern=nsamples_pattern,
                    nsamples_per_pattern_big,
                ),
            )
        end

        fpath = safesave(fpath_nsamples_per_pattern(factor), df)
        @info "Wrote Arrow file $fpath ."
    end

    return nothing
end

function analyse_nsamples_per_pattern()
    set_mytheme!()

    df = DataFrame()
    for fac in [1.0, 2.0]
        append!(
            df,
            copy(DataFrame(Arrow.Table(fpath_nsamples_per_pattern(fac)))),
        )
    end

    for rcm in [0.5, 0.8]
        let df = @chain df begin
                @rsubset :rcm == rcm
                @rtransform :nsamples_per_pattern_big_lt_20 =
                    count(<(20), values(:nsamples_per_pattern_big)) /
                    length(:nsamples_per_pattern_big)
                # @rtransform! :percentage_UMPsize_lt_20_final =
                #     count(<(20), :total) / length(:total)
                # @rsubset :K < 20
                # # Add an index over DGPs per grid point for plotting.
                sort([:sha_condset, :seeddgp])
                @groupby [:DX, :K, :rcm, :factor]
                @transform :idx = 1:length(:K)
                @rsubset :K != 20
            end
            function plot_lt(howmany)
                layers =
                    AOG.data(
                        @chain df begin
                            @rtransform :nsamples_per_pattern_lt =
                                count(
                                    <(howmany),
                                    values(:nsamples_per_pattern),
                                ) / length(:nsamples_per_pattern)
                        end
                    ) *
                    AOG.mapping(
                        :idx => L"\textbf{DGPs with} $r_\text{cov min}$=%$rcm",
                        :nsamples_per_pattern_lt => "Percentage of UMPs Sampled Less Than $howmany×";
                        color=:factor =>
                            (string ∘ Int) => "Dataset Size\nFactor",
                        row=:DX => AOG.nonnumeric,
                        col=:K => AOG.nonnumeric,
                        dodge=:factor => AOG.nonnumeric,
                    ) *
                    AOG.visual(BarPlot)
                return AOG.draw(
                    layers;
                    facet=(; linkyaxes=:minimal),
                    axis=(;
                        yticks=([0.0, 0.5, 1.0], ["0%", "50%", "100%"]),
                        yminorticks=[0.25, 0.75],
                        yminorticksvisible=true,
                        xticklabelsvisible=false,
                    ),
                )
            end

            for howmany in [20, 10, 5]
                fig = plot_lt(howmany)
                safesave(
                    plotsdir(
                        "analyse_N",
                        savename(
                            "less_samples_per_pattern_than",
                            (; howmany, rcm),
                            "pdf",
                        ),
                    ),
                    fig,
                )
                display(fig)
                println()
            end
        end
    end

    @chain df begin
        @rtransform! :rate_sampled_patterns =
            length(:nsamples_per_pattern) / length(:nsamples_per_pattern_big)
    end

    # All patterns are sampled at least once!
    @assert !any(df.rate_sampled_patterns .< 1)
    @info "All discovered patterns are sampled at least once :-)"

    return nothing
end
