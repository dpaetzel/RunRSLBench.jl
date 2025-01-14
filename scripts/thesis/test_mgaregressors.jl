using MGARegressors
using Random
using MLJ

using RSLModels.Models
using RunRSLBench.Experiments
using RunRSLBench.RuleSupport

function doit()
    N = 500
    DX = 3
    rng_data = Random.Xoshiro(7)

    (dgps, git_dgps) =
        Experiments.dgps(["642460"]; seedcs=1, seed=2, git=nothing)
    dgp = dgps[1, :dgp]

    X, y, _ = draw_data(rng_data, dgp, N)
    X = convert.(Float32, X)
    y = convert.(Float32, y)
    X = MLJ.table(X')

    rng = Random.Xoshiro(37)
    model = MGARegressor(; rng=rng, n_iter=100, init=:rejection)
    mach = machine(model, X, y)
    MLJ.fit!(mach; verbosity=0)

    @show MLJ.predict(mach, X)

    fitresult = fitted_params(mach)
    rsm = rsmodel(fitresult)

    hstry = history(fitresult, report(mach), X, y, dgp)

    return nothing
end
