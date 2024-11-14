using KittyTerminalImages
using Random
using Serialization

using RSLModels.Models

using RunRSLBench.Experiments

include("plots.jl")

function DrWatson._wsave(filename, model::Model, args...; kwargs...)
    return serialize(filename, model)
end

# `seedcs` is short for `seed_condset`.
function _gentasks(jobids; seedcs=1, seed=2, git=nothing, plots=true)
    set_mytheme!()

    if isnothing(git)
        git = gitdescribe()
    end

    @info "Loading selected condsets …"
    df = condsets(jobids; seed=seedcs, git=git)

    rng = Random.Xoshiro(seed)

    dpath = fpath_tasks(jobids, seedcs, seed, git)
    @info "Completing DGPs and serializing to $dpath …"
    for (cs, sha) in zip(df.condset, df.sha)
        dgp = draw_model(rng, cs)
        safesave(dpath * "/$sha.jls", dgp)
    end

    @info "Reading created DGPs from disk …"
    df[!, :dgp] = Experiments.dgp.(Ref(jobids), seedcs, seed, git, df.sha)

    if plots
        @info "Showing examples of two-dimensional DGPs …"
        for (K, rcm) in Iterators.product([1, 4, 9], [0.5f0, 0.8f0])
            df_ = @subset df :DX .== 2 .&&
                       :rate_coverage_min .== rcm .&&
                       :K .== K

            local fig = analyse_dgp(df_)
            safesave(
                plotsdir("gentasks", savename("DGP", (@dict K rcm), "pdf")),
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
