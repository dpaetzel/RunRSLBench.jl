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

@main function genalldatasets(; notsmall::Bool=false)
    ntrain = 3
    ntest = 3
    seeddata_start = 100
    seeddata_test_offset = 1000

    (; dgps, git_dgps) = getdgps()

    # A bit awkward but Comonicon expects Boolean flags to have a default value
    # of `false`.
    postfix = if !notsmall
        "_small"
    else
        ""
    end

    @showprogress for row in shuffle(eachrow(dgps))
        (; dgp, dgpmeta) = loaddgp(row, git_dgps)

        fpaths = Dict(
            "trainingdata$postfix" => [],
            "testdata$postfix" => [],
            "mach_stdz$postfix" => [],
        )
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
            fpath = fpath_dataset("trainingdata$postfix", dgp, dgpmeta, seed)
            safesave(fpath, df)
            push!(fpaths["trainingdata$postfix"], fpath)
        end
        for (seed, (X, y, M, y_pred_dgp)) in datas_test
            # NOTE We silently drop M here, I don't think I ever use it rn.
            df = DataFrame(X', :auto)
            df[!, :y] = y
            df[!, :y_pred_dgp] = y_pred_dgp
            fpath = fpath_dataset("testdata$postfix", dgp, dgpmeta, seed)
            safesave(fpath, df)
            push!(fpaths["testdata$postfix"], fpath)
        end
        # Not nice that this is a singleton vector but whatever.
        push!(fpaths["mach_stdz$postfix"], fpath_mach_stdz(dgp, dgpmeta))
        safesave(only(fpaths["mach_stdz$postfix"]), mach_stdz)
        safesave(fpath_fpaths(dgpmeta), (; dgpmeta, fpaths))
        @info "✅ Wrote dataset to disk"
    end

    return nothing
end
