using DataFramesMeta
using KittyTerminalImages
using Random
using Serialization

using RSLModels.Models

using RunRSLBench.Experiments
using RunRSLBench.Plots

function DrWatson._wsave(filename, model::Model, args...; kwargs...)
    return serialize(filename, model)
end

# `seedcs` is short for `seed_condset`.
function _gendgps(jobids; seedcs=1, seed=2, git=nothing, plots=true)
    set_mytheme!()

    # Not that nice, in theory it could may be useful to have `_gendpgs` be able
    # to work with condsets created at a different commit than the current one
    # used to run `_gendgps`.
    if isnothing(git)
        git = gitdescribe()
    end

    @info "Loading selected condsets …"
    df = condsets(jobids; seed=seedcs, git=git)
    @rename! df :shacondset = :sha

    rng = Random.Xoshiro(seed)
    # Draw a seed for each condset.
    seeds_dgp = rand(rng, 0:typemax(Int), nrow(df))

    dpath = fpath_tasks(jobids, seedcs, seed, git)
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
        unzip(Experiments.dgp.(Ref(jobids), seedcs, seed, git, df.shacondset))
    df[!, :seeddgp] = seeddgp
    df[!, :dgp] = dgp

    if plots
        @info "Showing examples of two-dimensional DGPs …"
        for (K, rcm) in Iterators.product([1, 4, 9], [0.5f0, 0.8f0])
            df_ = @subset df :DX .== 2 .&&
                       :rate_coverage_min .== rcm .&&
                       :K .== K

            local fig = analyse_dgp(df_)
            safesave(
                plotsdir("gendgps", savename("DGP", (@dict K rcm), "pdf")),
                fig,
            )
            display(fig)
            println()
        end
    end

    return nothing
end

function analyse_dgp(rng, df)
    fig = Figure(;
        size=(600, 600),
        # To combine strokecolor with linestyle have to define a palette.
        palette=(; linestyle=[:solid, :dash, :dot, :dashdot],),
    )
    idxs = gridindices(nrow(df))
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
        )

        T = Float32
        # Quite a lot of points but otherwise we get even more ugly
        # interpolation artifacts.
        X = grid([0.0f0, 0.0f0], [1.0f0, 1.0f0], 100)
        y = output_mean(dgp, X)
        # Number of possible combinations of intervals (i.e. number of possible
        # y values). Each of the `K` rules may or may not match (and the default
        # rule matches always but the default rule is not part of `row.K`).
        nlevels = 2^(row.K)
        # TODO Constant interpolation would be better visually
        contourf!(
            ax,
            X[1, :],
            X[2, :],
            y;
            levels=0:(1 / nlevels):1,
            mode=:relative,
        )
    end
    # Since all `contourf`s are relative, can use colorbar of any of them.
    fig[1:2, 4] = Colorbar(fig[1, 1])

    return fig
end
analyse_dgp(df) = analyse_dgp(Random.default_rng(), df)

function grid(mins, maxs, nperdim)
    return reduce(
        hcat,
        [
            collect(t) for
            t in reduce(Iterators.product, LinRange.(mins, maxs, nperdim))
        ],
    )
end
