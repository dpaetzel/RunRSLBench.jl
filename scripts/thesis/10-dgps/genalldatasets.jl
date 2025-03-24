using Comonicon
using DrWatson
using Random

using RunRSLBench.Experiments

function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    return serialize(filename, nt)
end

@main function genalldatasets()
    ntrain = 3
    ntest = 3
    seeddata_start = 100
    seeddata_test_offset = 1000

    (; dgps, git_dgps) = getdgps()

    @showprogress for row in shuffle(eachrow(dgps))
        (; dgp, dgpmeta) = loaddgp(row, git_dgps)

        out = gendatasets(
            dgp,
            ntrain,
            ntest,
            seeddata_start,
            seeddata_test_offset,
        )
        # The next statement should rather be a `savedataset` in `loaddgps.jl`,
        # I guess.
        safesave(
            fpath_datasets(dgp, dgpmeta),
            merge(
                (;
                    dgpmeta,
                    ntrain,
                    ntest,
                    seeddata_start,
                    seeddata_test_offset,
                    gitcommit=gitdescribe(),
                ),
                out,
            ),
        )
        @info "✅ Wrote dataset to disk"
    end

    return nothing
end
