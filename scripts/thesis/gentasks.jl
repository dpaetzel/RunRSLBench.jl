using KittyTerminalImages
using Random
using Serialization

using RSLModels.Experiments
using RSLModels.Models

include("plots.jl")

# `seedcs` is short for `seed_condset`.
function gentasks(jobids; seedcs=1, seed=2, git=nothing, plots=true)
    set_mytheme!()

    if isnothing(git)
        git = gitdescribe()
    end

    @info "Loading selected condsets …"
    df = condsets(jobids, seedcs, git)

    rng = Random.Xoshiro(seed)

    dpath = fpath_tasks(jobids, seedcs, seed, git)
    @info "Completing models and serializing to $dpath …"
    for (cs, sha) in zip(df.condset, df.sha)
        model = draw_model(rng, cs)
        safesave(dpath * "/models/$sha.jls", model)
    end

    @info "Reading created models from disk …"
    df[!, :model] = _model.(Ref(jobids), df.sha; (; seedcs, seed, git)...)

    if plots
        @info "Showing examples of two-dimensional models …"
        for (K, rcm) in Iterators.product([1, 4, 9], [0.5f0, 0.8f0])
            df_ = @subset df :DX .== 2 .&&
                       :rate_coverage_min .== rcm .&&
                       :K .== K

            local fig = analyse_model(df_)
            safesave(
                plotsdir("gentasks", savename("Model", (@dict K rcm), "pdf")),
                fig,
            )
            display(fig)
            println()
        end
    end

    return nothing
end

function _model(jobids, sha; seedcs=1, seed=2, git=nothing)
    if isnothing(git)
        git = gitdescribe()
    end

    dpath = fpath_tasks(jobids, seedcs, seed, git)
    return deserialize(dpath * "/models/" * sha * ".jls")
end

function analyse_model(rng, df)
    fig = Figure(;
        size=(600, 600),
        # To combine strokecolor with linestyle have to define a palette.
        palette=(; linestyle=[:solid, :dash, :dot, :dashdot],),
    )
    idxs = gridindices(nrow(df))
    for (row, idx) in zip(eachrow(df), idxs)
        model = row.model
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
        y = output_mean(model, X)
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
analyse_model(df) = analyse_model(Random.default_rng(), df)

function grid(mins, maxs, nperdim)
    return reduce(
        hcat,
        [
            collect(t) for
            t in reduce(Iterators.product, LinRange.(mins, maxs, nperdim))
        ],
    )
end
