using ProgressMeter
using Random
using RSLModels.Models
using StatsBase
using MLJ

using RunRSLBench.Experiments

function mae(ypred, y)
    return mean(abs.(ypred .- y))
end

function mae_lbound(
    rng,
    dgp,
    mach_stdz,
    X::AbstractMatrix,
    y_pred_dgp;
    α=0.001,
    ε=1e-4,
    niter0=8_000,
    nitermax=1_000_000,
)
    # Precompute.
    M = Models.match(dgp, X)

    # Preallocate.
    ynew = Vector{eltype(X)}(undef, size(X, 2))

    # Collect data here. `maesall` is the concatenation of all batches
    # whereas `maes` is the current batch (batches are used to monitor
    # convergence).
    maesall = []
    maes = []

    # Number of iterations to run until convergence is checked next.
    nbatch = niter0

    lbound_old = NaN

    while true
        # Sample a new `y` vector.
        output!(rng, ynew, dgp, X; matching_matrix=M)

        # Compute MAE of the Bayes-optimal predictor/DGP median model. The
        # outputs of the DGP mean/median model was stored upon data
        # generation. Note that the DGP median model is the same as the DGP
        # mean model due to the output distribution for each input `x` being
        # normal.
        push!(maes, mae(y_pred_dgp, MLJ.transform(mach_stdz, ynew)))

        iter = length(maes)

        # If another batch was completed.
        if iter >= nbatch
            # In-place sort.
            sort!(maes)

            # Compute order statistic of current batch (don't use `quantile`
            # for finer control).
            k = ceil(Int, α * iter)
            # Go down one step to make MAE strictly smaller just to be on
            # the safe side.
            k_safe = max(1, k - 1)
            lbound = maes[k_safe]

            if isnan(lbound_old)
                lbound_old = lbound
            elseif abs(lbound - lbound_old) < ε ||
                   length(maesall) + iter >= nitermax
                # Set this to the current value and use that outside the
                # loop.
                lbound_old = lbound
                break
            end

            lbound_old = lbound
            nbatch *= 2

            # Store current batch, start a new batch.
            append!(maesall, maes)
            maes = []
        end

        if iter > nitermax
            error("did not converge within $nitermax iterations")
        end
    end
    return lbound_old
end

function doit(; α=0.001, ε=1e-4, niter0=8_000, nitermax=1_000_000, seed=14)
    rng = Random.Xoshiro(seed)

    dfdgps, gitdgps = getdgps()

    @showprogress for row in eachrow(dfdgps)
        (; dgp, dgpmeta) = loaddgp(row, gitdgps)
        # TODO Do this for test data as well
        datas = loadtrainingdata(dgp, dgpmeta)

        # TODO Do this for all datasets
        # TODO Do this for all combinations of datasets
        data = datas[100]

        mach_stdz = loadstdz(dgpmeta)
        out = mae_lbound(
            rng,
            dgp,
            mach_stdz,
            Matrix(data.X)',
            data.y_pred_dgp;
            α,
            ε,
            niter0,
            nitermax,
        )

        # TODO now store `out`, then do this for datas[101], datas[102], and test
        # data sets and combinations

        Main.@infiltrate
        error("Infiltrated")
    end

    return nothing
end
