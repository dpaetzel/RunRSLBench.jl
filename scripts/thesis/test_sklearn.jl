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
using MLJ
using RSLModels.Models
using Random
using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.RuleSupport
using RunRSLBench.SklearnDT
using RunRSLBench.SklearnDT.Utils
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

        for nnodesmax in [5, nothing]
            @show nnodesmax
            if !isnothing(nnodesmax)
                for nn in 1:nnodesmax
                    @show nn
                    graph = Utils.tograph(fitresult; nnodesmax=nn)
                    display(Utils.plotdt(graph))
                    println()
                end
            else
                graph = Utils.tograph(fitresult)
                display(Utils.plotdt(graph))
                println()
            end

            @show nnodesmax
            rs = rules(DTRegressor, fitresult; nnodesmax=nnodesmax)
            @info "Has $(length(rs.intervals)) rules."

            @show nnodesmax
            fig = plotvsdgp(dgp, rs.intervals)
            display(fig)
            println()
        end
    end
    return nothing
end
