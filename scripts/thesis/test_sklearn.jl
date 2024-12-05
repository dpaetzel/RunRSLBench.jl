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

function doit()
    N = 300
    DX = 3
    X, y = MLJ.table(rand(N, DX)), randn(N)

    model = DTRegressor(; max_depth=3)
    mach = machine(model, X, y)
    fit!(mach)

    @show fitted_params(mach).fitresult
    display(predict(mach, MLJ.table(rand(10, DX))))

    fitresult = fitted_params(mach).fitresult

    graph = Utils.tograph(fitresult)
    display(Utils.plotdt(graph))
    println()

    rs = rules(DTRegressor, fitresult)
    for (cond, pred) in zip(rs.intervals, rs.preds)
        println("[$(cond.lbound), $(cond.ubound)] => $pred")
    end
    return nothing
end
