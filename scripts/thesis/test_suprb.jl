using BenchmarkTools
using RunRSLBench.SupRB
using MLJ
using Random

N = 500
DX = 3
rng_data = Random.Xoshiro(31)
X = rand(rng_data, N, DX)
y = rand(rng_data, N)
X = MLJ.table(X)

function doit(; X=X, y=y)
    model = SupRBRegressor(; rng=7, n_iter=4)
    mach = machine(model, X, y)
    fit!(mach)

    ypred = predict(mach, X)

    @show mae(y, ypred)

    return nothing
end

# @benchmark doit() seconds = 150
