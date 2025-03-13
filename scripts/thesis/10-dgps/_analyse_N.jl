using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

using DataFrames
using DataFramesMeta
using DrWatson
using LandscapeSimple
using Random
using Serialization
using StatsBase

using RSLModels.Models
using RSLModels.Intervals

using RunRSLBench.Plots

include("loaddgps.jl")

function DrWatson._wsave(filename, fig::Figure, args...; kwargs...)
    return CairoMakie.save(filename, fig)
end

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    return serialize(filename, nt)
end

const fpath =
    datadir("10-dgps", "analyse_N", savename("analyse_N", (;), "jls"))

function simulate(; testonly=false)
    dgps, gitdgps = getdgps()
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
        Xbig = Matrix{Float32}(undef, DX, 2^m)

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
    if isnothing(df)
        df = deserialize(fpath).df
    end

    @transform! df :N = :N ./ 100

    # Columns of the figure correspond to input space dimensionalities.
    DXs = sort(unique(df.DX))
    cols = Dict(DXs .=> 1:length(DXs))
    # Rows correspond to rate_coverage_min.
    rcms = sort(unique(df.rcm))
    rows = Dict(rcms .=> 1:length(rcms))

    fig = Figure(; size=(400 * length(cols), 600))
    for row in eachrow(unique(@select df :DX :rcm))
        figrow = rows[row.rcm]
        # Columns of the figure correspond to input space dimensionalities.
        figcol = cols[row.DX]
        ax = Axis(
            fig[figrow, figcol];
            xtickformat=x -> string.(convert.(Int, x)),
            # ytickformat=y -> string.(convert.(Int, y)),
            yscale=log10,
        )
        # colors = Dict()
        df_ax = @subset df :DX .== row.DX .&& :rcm .== row.rcm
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
                color=first(sdf.K),
                colorrange=(minimum(df.K), maximum(df.K)),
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
            scatter!(
                ax,
                sdf.N[perm],
                sdf.nmatch_unique_mean[perm];
                label=string(key),
                color=first(sdf.K),
                colorrange=(minimum(df.K), maximum(df.K)),
            )
            lines!(
                ax,
                sdf.N[perm],
                sdf.nmatch_unique_mean[perm];
                color=first(sdf.K),
                colorrange=(minimum(df.K), maximum(df.K)),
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
    for rcm in rcms
        Label(
            fig[rows[rcm], addedone ? end : end + 1],
            prettyval(:rate_coverage_min, rcm);
            tellheight=false,
            rotation=pi / 2,
        )
        addedone = true
    end
    for DX in DXs
        Label(fig[0, cols[DX]], prettyval(:DX, DX); tellwidth=false)
    end

    Label(
        fig[end + 1, :],
        L"\textbf{Number of Data Points }$N/100$";
        tellwidth=false,
    )
    Label(
        fig[:, begin - 1],
        L"\textbf{Number of Unique Matching Patterns}";
        tellheight=false,
        rotation=pi / 2,
    )
    Kmin, Kmax = (minimum(df.K), maximum(df.K))
    Colorbar(
        fig[1:(end - 1), end + 1];
        limits=(Kmin, Kmax),
        colormap=:viridis,
        label=L"\textbf{Number of Conditions} $K$",
    )
    linkyaxes!(contents(fig[(begin + 1):(end - 1), (begin - 1):(end - 2)])...)
    fpath_save = plotsdir("analyse_N", savename("NPatterns", (;), "pdf"))
    safesave(fpath_save, fig)
    display(fig)
    println()

    Main.@infiltrate
    error("Infiltrated")

    # Old plotting caode based on nested dictionaries.
    if false
        fig_matchpatterns = Figure()
        # All pattern counts:
        # [v for lvl1 in values(cms) for lvl2 in values(lvl1) for v in values(lvl2)]
        npatterns_all =
            [length(lvl2) for lvl1 in values(cms) for lvl2 in values(lvl1)]
        npatterns_min = minimum(npatterns_all)
        npatterns_max = maximum(npatterns_all)
        ax = Axis(
            fig_matchpatterns[1, 1];
            xticks=(
                Ns[[1; (end - 5):end]],
                LaTeXString.(
                    "2^{" .* string.(convert.(Int, log2.(Ns))) .* "}"
                )[[1; (end - 5):end]],
            ),
            title="DGP $(first(dgpmeta.sha_condset, 8)), " * "DX=$DX, K=$K",
            xlabel=L"\textbf{Number of Data Points} $N$",
            ylabel="Number of Unique Matching Patterns",
            yticks=LinearTicks(4),
            yautolimitmargin=(0.01f0, 0.2f0),
        )
        for s in seeddatas
            local Ns = collect(keys(cms[s]))
            local npatterns = length.(collect(values(cms[s])))
            perm = sortperm(Ns)
            scatter!(
                ax,
                Ns[perm],
                npatterns[perm];
                label="Data seed $s",
                marker='+',
                markersize=20,
            )
            lines!(ax, Ns[perm], npatterns[perm]; alpha=0.2, linestyle=:dash)
        end
        axislegend(ax; position=:rb)
        display(fig_matchpatterns)
        println()

        # Log data distribution.
        @warn "Data distribution is not logged yet!"
        # mktempdir() do path
        #     fpath = path * "/matchpatterns.pdf"
        #     CairoMakie.save(fpath, fig_matchpatterns)
        #     logartifact(mlf, mlfrun, fpath)
        #     return nothing
        # end
    end
end
