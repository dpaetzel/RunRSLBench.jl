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

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    @warn "Reconsider to not serialize (this is not future proof!)"
    return serialize(filename, nt)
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

        fpaths =
            Dict("trainingdata" => [], "testdata" => [], "mach_stdz" => [])
        (; datas, datas_test, mach_stdz) = gendatasets(
            dgp,
            ntrain,
            ntest,
            seeddata_start,
            seeddata_test_offset,
        )
        for (seed, (X, y, M, y_pred_dgp)) in datas
            # NOTE We silently drop M here, I don't think I ever use it rn.
            df = DataFrame(X', :auto)
            df[!, :y] = y
            df[!, :y_pred_dgp] = y_pred_dgp
            fpath = fpath_dataset("trainingdata", dgp, dgpmeta, seed)
            safesave(fpath, df)
            push!(fpaths["trainingdata"], fpath)
        end
        for (seed, (X, y, M, y_pred_dgp)) in datas_test
            # NOTE We silently drop M here, I don't think I ever use it rn.
            df = DataFrame(X', :auto)
            df[!, :y] = y
            df[!, :y_pred_dgp] = y_pred_dgp
            fpath = fpath_dataset("testdata", dgp, dgpmeta, seed)
            safesave(fpath, df)
            push!(fpaths["testdata"], fpath)
        end
        # Not nice that this is a singleton vector but whatever.
        push!(fpaths["mach_stdz"], fpath_mach_stdz(dgp, dgpmeta))
        safesave(only(fpaths["mach_stdz"]), mach_stdz)
        safesave(fpath_fpaths(dgpmeta), (; dgpmeta, fpaths))
        @info "✅ Wrote dataset to disk"
    end

    return nothing
end
