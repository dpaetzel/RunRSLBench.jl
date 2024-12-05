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

using MLJ
using RunRSLBench.SklearnDT
using RunRSLBench.SklearnDT.Utils
using RunRSLBench.RuleSupport
using KittyTerminalImages
using Random
using Serialization
using RunRSLBench.Experiments
using RSLModels.Models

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

    @info "Plotting DGP …"
    poly(
        dgp.conditions;
        color=:transparent,
        strokewidth=2,
        cycle=Cycle([:strokecolor => :color, :linestyle]; covary=true),
    )
    display(current_figure())

    K_max = 128
    for (doprune, usemaxdepth) in
        Iterators.product([false, true], [false, true])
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
            ccp_alpha=doprune ? 0.001 : 0.0,
        )
        mach = machine(model, X, y)
        fit!(mach)

        @show fitted_params(mach).fitresult
        display(predict(mach, X_test))

        fitresult = fitted_params(mach).fitresult

        graph = Utils.tograph(fitresult)
        display(Utils.plotdt(graph))
        println()

        rs = rules(DTRegressor, fitresult)
        @info "Has $(length(rs.intervals)) rules."
        # for (cond, pred) in zip(rs.intervals, rs.preds)
        #     println("[$(cond.lbound), $(cond.ubound)] => $pred")
        # end

        # fig = Figure(; palette=(; linestyle=[:solid, :dash, :dot, :dashdot],))
        local fig = Figure()
        ax = Axis(fig[1, 1])
        for cond in rs.intervals
            poly!(
                ax,
                cond;
                color=:transparent,
                strokewidth=2,
                cycle=Cycle([:strokecolor => :color, :linestyle]; covary=true),
            )
        end
        display(fig)
        println()
    end
    return nothing
end
