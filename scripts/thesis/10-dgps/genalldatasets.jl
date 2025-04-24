using Arrow
using Comonicon
using DrWatson
using Random
using MLJ: Machine
using Serialization

using RunRSLBench.Experiments

function DrWatson._wsave(filename, mach::Machine, args...; kwargs...)
    return serialize(filename, mach)
end

function DrWatson._wsave(filename, df::DataFrame, args...; kwargs...)
    return Arrow.write(filename, df)
end

@main function genalldatasets()
    ntrain = 3
    ntest = 3
    seeddata_start = 100
    seeddata_test_offset = 1000

    (; dgps, git_dgps) = getdgps()

    @showprogress for row in shuffle(eachrow(dgps))
        (; dgp, dgpmeta) = loaddgp(row, git_dgps)

        (; datas, datas_test, preds_dgp, mach_stdz) = gendatasets(
            dgp,
            ntrain,
            ntest,
            seeddata_start,
            seeddata_test_offset,
        )
        for (seed, (X, y, M)) in datas
            # NOTE We silently drop M here, I don't think I ever use it rn.
            df = DataFrame(X', :auto)
            df[!, :y] = y
            safesave(fpath_dataset("trainingdata", dgp, dgpmeta, seed), df)
        end
        datas_test = Dict(datas_test)
        preds_dgp = Dict(preds_dgp)
        for seed in keys(datas_test)
            X, y, M = datas_test[seed]
            df = DataFrame(X', :auto)
            df[!, :y] = y
            df[!, :y_pred_dgp] = preds_dgp[seed]
            safesave(fpath_dataset("testdata", dgp, dgpmeta, seed), df)
        end
        safesave(fpath_mach_stdz(dgp, dgpmeta), mach_stdz)
        @info "✅ Wrote dataset to disk"
    end

    return nothing
end
