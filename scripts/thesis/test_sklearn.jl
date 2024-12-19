# Old, without my MLJ interface.
#
# using PyCall
#
# sklearn_tree = pyimport("sklearn.tree")
#
# N = 300
# X = rand(3, N)
# y = rand(N)
# model = sklearn_tree.DecisionTreeRegressor().fit(X', y)
# display(model)

using KittyTerminalImages
using Distributions
using MLJ
using Random
using RSLModels.LocalModels
using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.RuleSupport
using RunRSLBench.SklearnDT
using RunRSLBench.SklearnDT.Utils
using RSLModels.Intervals
using RSLModels.Models
using RSLModels.ScoresLiterate
using Serialization

function doit()
    @info "Loading DGP …"
    dgp = Experiments.dgps(["642460"])[1][1, "dgp"]
    DX = dimensions(dgp)
    N = 300
    rng_data = Random.Xoshiro(1)
    X, y = draw_data(rng_data, dgp, N)
    X = MLJ.table(X')
    X_test, y_test = draw_data(rng_data, dgp, 10)
    X_test = MLJ.table(X_test')

    # Ugly, but we need standardized `y` later.
    machstand = machine(Standardizer(), y)
    fit!(machstand; verbosity=0)
    ystand = MLJ.transform(machstand, y)

    K_max = 128
    for (doprune, usemaxdepth) in
        Iterators.product([true, false], [false, true])
        if !doprune
            @info "Running without pruning …"
        else
            @info "Running with pruning …"
        end
        if usemaxdepth
            @info "Using max_depth …"
        else
            @info "Using max_leaf_nodes …"
        end
        model = DTRegressor(;
            max_depth=usemaxdepth ? log2(K_max) : nothing,
            max_leaf_nodes=!usemaxdepth ? K_max : nothing,
            rng=1,
            ccp_alpha=doprune ? 0.01 : 0.0,
        )

        mach = machine(
            TransformedTargetModel(
                model;
                # Be careful here, probabilistic models are not
                # supported (sample space transforms differ from
                # deterministic transforms).
                transformer=Standardizer(),
            ),
            X,
            y,
        )
        fit!(mach)

        display(predict(mach, X_test))

        fitresult = fitted_params(mach).model

        graph = Utils.tograph(fitresult)

        fig = Figure(; size=(600, 800))

        nnodesmaxmax = fitresult.tree_.node_count
        idxs = gridindices(nnodesmaxmax + 1)
        ax = Axis(fig[idxs[1]...]; title="DGP")
        for cond in dgp.conditions
            poly!(ax, cond; args_poly_condset...)
        end
        disss = []
        maes = []
        for (idx, nnodesmax) in zip(idxs[2:end], 1:nnodesmaxmax)
            local model =
                convert(Models.Model{Float32}, fitresult; nnodesmax=nnodesmax)
            ypred = output_mean(model, Tables.matrix(X)')
            push!(maes, MLJ.mae(ystand, ypred))

            diss = ScoresLiterate.dissim(
                dgp.conditions,
                model.conditions,
                Tables.matrix(X)',
            )
            push!(disss, diss)

            if nnodesmax <= 8
                local ax = Axis(
                    fig[idx...];
                    title=L"n_\text{iter}=%$nnodesmax,\ \Delta=%$(round(diss, digits=2))",
                )
                for cond in model.conditions
                    poly!(ax, cond; args_poly_condset...)
                end
            end
        end

        ax = Axis(fig[(end + 1):(end + 2), 1:(end - 1)])
        Utils.plotdt!(ax, graph)

        # Plot final condset as well.
        model_final = convert(Models.Model{Float32}, fitresult)
        condset = model_final.conditions
        diss =
            ScoresLiterate.dissim(dgp.conditions, condset, Tables.matrix(X)')
        ax = Axis(
            fig[end - 1, end];
            title=L"n_\text{iter}=%$(fitresult.tree_.node_count),\ \Delta=%$(round(diss, digits=2))",
        )
        for cond in condset
            poly!(ax, cond; args_poly_condset...)
        end

        ax1 = Axis(
            fig[end, end];
            xticks=[1, round(Int, length(disss) / 2), length(disss)],
            ylabel="MAE",
            xlabel=L"n_{\text{iter}}",
            # yscale=log10,
        )
        ax2 = Axis(fig[end, end]; ylabel=L"\Delta", yaxisposition=:right)
        hidespines!(ax2)
        hidexdecorations!(ax2)
        ndata = length(disss)
        plt! = if ndata <= 30
            scatterlines!
        else
            lines!
        end
        plt!(
            ax1,
            1:ndata,
            maes;
            label="MAE",
            color=1,
            colormap=Makie.wong_colors(),
            colorrange=(1, 7),
        )
        plt!(
            ax2,
            1:ndata,
            disss;
            label=L"\Delta",
            color=2,
            colormap=Makie.wong_colors(),
            colorrange=(1, 7),
        )
        # axislegend(ax1; backgroundcolor=:transparent, position=(0.0, 0.5))
        # Legend([ax1, ax2])

        display(fig)
        println()
        fpath = safesave(
            plotsdir(
                "test_sklearn",
                savename((; doprune, usemaxdepth), "pdf"),
            ),
            fig,
        )
    end
    return nothing
end
