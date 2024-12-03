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

N = 300
X, y = MLJ.table(rand(300, 2)), randn(300)

model = DTRegressor(; max_depth=2)
mach = machine(model, X, y)
fit!(mach)

@show fitted_params(mach).fitresult
display(predict(mach, MLJ.table(rand(10, 2))))
