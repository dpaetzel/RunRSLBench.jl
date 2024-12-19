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
            local rs = rules(DTRegressor, fitresult; nnodesmax=nnodesmax)
            condset = convert.(Intervals.Interval{Float32}, rs.intervals)

            # <Hacky way of computing intermediate fit>
            #
            # If use, would have to check whether really correct.
            lomoconsts = convert.(Float32, rs.preds)
            # Ensure that default rule has low mixing weight. All others get a
            # mixing weight of 1 since they do not overlap anyways.
            coefsmix = fill(1.0f0, length(lomoconsts) - 1)
            push!(coefsmix, nextfloat(zero(Float32)))
            modelpartial = Models.Model{Float32}(
                condset,
                ConstantModel{Float32}.(Normal.(lomoconsts, 0.0f0), 1.0f0),
            )
            machstand = machine(Standardizer(), y)
            fit!(machstand; verbosity=0)
            ystand = MLJ.transform(machstand, y)
            ypred = output_mean(modelpartial, Tables.matrix(X)')
            push!(maes, MLJ.mae(ystand, ypred))
            # </Hacky way of computing intermediate fit>

            diss = ScoresLiterate.dissim(
                dgp.conditions,
                condset,
                Tables.matrix(X)',
            )
            push!(disss, diss)

            if nnodesmax <= 8
                local ax = Axis(
                    fig[idx...];
                    title=L"n_\text{iter}=%$nnodesmax,\ \Delta=%$(round(diss, digits=2))",
                )
                for cond in condset
                    poly!(ax, cond; args_poly_condset...)
                end
            end
        end

        ax = Axis(fig[(end + 1):(end + 2), 1:(end - 1)])
        Utils.plotdt!(ax, graph)

        # Plot final condset as well.
        local rs = rules(DTRegressor, fitresult)
        condset = convert.(Intervals.Interval{Float32}, rs.intervals)
        diss =
            ScoresLiterate.dissim(dgp.conditions, condset, Tables.matrix(X)')
        ax = Axis(
            fig[end - 1, end];
            title=L"n_\text{iter}=%$(fitresult.tree_.node_count),\ \Delta=%$(round(diss, digits=2))",
        )
        for cond in condset
            poly!(ax, cond; args_poly_condset...)
        end

        ax = Axis(
            fig[end, end];
            xticks=[1, round(Int, length(disss) / 2), length(disss)],
            # ylabel=L"\Delta",
            xlabel=L"n_{\text{iter}}",
        )
        scatterlines!(ax, 1:length(disss), disss; label=L"\Delta")
        scatterlines!(ax, 1:length(maes), maes; label="MAE")
        axislegend(ax; backgroundcolor=:transparent, position=(0.0, 0.5))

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
