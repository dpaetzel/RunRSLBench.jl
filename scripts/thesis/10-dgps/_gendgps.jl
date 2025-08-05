using DataFramesMeta
using KittyTerminalImages
using Random
using Serialization
using StatsBase

using RSLModels.Models
using RSLModels.Models.Serialization

using RunRSLBench.Experiments
using RunRSLBench.Plots

function DrWatson._wsave(filename, model::Models.Model, args...; kwargs...)
    return serializemodel(filename, model)
end

# `seedcs` is short for `seed_condset`.
function _gendgps(jobid; seedcs=1, seed=2, git, plots=true)
    set_mytheme!()

    @info "Loading selected condsets …"
    df = Experiments.selectedcondsets(jobid; seed=seedcs, git=git)
    @rename! df :shacondset = :sha

    rng = Random.Xoshiro(seed)
    # Draw a seed for each condset.
    seeds_dgp = rand(rng, 0:typemax(Int), nrow(df))

    dpath = fpath_dgps(jobid, seedcs, seed, git)
    @info "Completing DGPs and serializing to $dpath …"
    for (cs, shacondset, seeddgp) in zip(df.condset, df.shacondset, seeds_dgp)
        dgp = draw_model(rng, cs)
        # TODO Put this into Experiments to have storing and loading in one place
        safesave(
            dpath * "/" * savename(@dict shacondset seeddgp) * ".jls",
            dgp,
        )
    end

    @info "Reading created DGPs from disk …"
    # Thanks, https://stackoverflow.com/a/53645744 .
    unzip(a) = map(x -> getfield.(a, x), fieldnames(eltype(a)))
    seeddgp, dgp =
        unzip(Experiments.dgp.(jobid, seedcs, seed, git, df.shacondset))
    df[!, :seeddgp] = seeddgp
    df[!, :dgp] = dgp

    if plots
        @info "Showing examples of two-dimensional DGPs …"
        for (K, rcm) in Iterators.product([1, 4, 9], [0.5, 0.8])
            let df = @subset df :DX .== 2 .&&
                           :rate_coverage_min .== rcm .&&
                           :K .== K

                # CairoMakie.save("scatter-$K-$rcm.png", analyse_dgp(df; checkcolors=true))
                # CairoMakie.save("contourf-$K-$rcm.png", analyse_dgp(df; checkcolors=true))
                display(analyse_dgp(df; checkcolors=true))
                println()

                local fig = analyse_dgp(df)
                safesave(
                    plotsdir("gendgps", savename("DGP", (@dict K rcm), "pdf")),
                    fig,
                )
                display(fig)
                println()
            end
        end
    end

    return nothing
end

function analyse_dgp(rng, df; checkcolors=false)
    ncols = 4
    idxs = gridindices(nrow(df); ncolumns=ncols)
    # Ugly af but gets the job done.
    nrows = length(unique(first.(idxs)))
    fig = Figure(;
        # size=(200 * ncols, 200 * nrows),
        # To combine strokecolor with linestyle have to define a palette.
        palette=(; linestyle=[:solid, :dash, :dot, :dashdot],),
        figure_padding=(10, 10, 10, 10),
    )
    # idxs = gridindices(nrow(df))
    for (row, idx) in zip(eachrow(df), idxs)
        dgp = row.dgp
        ax = Axis(
            fig[idx...];
            limits=((-0.05, 1.05), (-0.05, 1.05)),
            yticks=([0, 0.5, 1], ["0", "", "1"]),
            xticks=([0, 0.5, 1], ["0", "", "1"]),
            title=prettyval(
                :rate_overlap,
                round.(row.rate_overlap, sigdigits=2),
            ),
            height=200,
            width=200,
        )
        hidespines!(ax)
        hidedecorations!(ax)

        # Quite a lot of points but otherwise we get even more ugly
        # interpolation artifacts.
        X = grid([0.0, 0.0], [1.0, 1.0], 100)
        y = output_mean(dgp, X)
        yvals = sort(unique(y))

        levels = LinRange(0, 1, 100)

        # TODO Constant interpolation would be better visually
        contourf!(ax, X[1, :], X[2, :], y; levels)
        # scatter!(ax, X[1, :], X[2, :];
        #          color=y,
        #          marker=Rect,
        #          markersize=1 / nmarkers,
        #          markerspace=:data)

        # Check colors by adding an uglily placed y-value to each area.
        if checkcolors
            for idx in eachindex(yvals)
                # idx2 = findfirst(==(yvals[idx]), y)
                # idx2 = findall(==(yvals[idx]), y)[10]
                idxs = findall(==(yvals[idx]), y)
                idx2 = sample(rng, idxs)
                text!(
                    ax,
                    string(round(y[idx2]; digits=2));
                    position=(X[1, idx2], X[2, idx2]),
                    color=:white,
                    overdraw=true,
                    fontsize=6,
                    # align=(:left, :baseline),
                    align=(:left, :bottom),
                )
                scatter!(
                    ax,
                    [X[1, idx2]],
                    [X[2, idx2]];
                    color=:white,
                    overdraw=true,
                    marker='+',
                )
            end
        end

        for cond in dgp.conditions
            poly!(
                ax,
                cond;
                color=:transparent,
                strokecolor=:black,
                strokewidth=2,
                cycle=Cycle([:strokecolor => :color, :linestyle]; covary=true),
            )
        end
    end
    # Since all `contourf`s are relative, can use colorbar of any of them.
    # fig[:, end + 1] = Colorbar(fig[1, 1])
    fig[:, end + 1] = Colorbar(fig[:, :]; colorrange=(0, 1))

    resize_to_layout!(fig)

    return fig
end
analyse_dgp(df; kwargs...) = analyse_dgp(Random.default_rng(), df; kwargs...)

function grid(mins, maxs, nperdim)
    return reduce(
        hcat,
        [
            collect(t) for
            t in reduce(Iterators.product, LinRange.(mins, maxs, nperdim))
        ],
    )
end
