using Comonicon

include("loaddgps.jl")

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

        (; datas, datas_test) = gendatasets(
            dgp,
            ntrain,
            ntest,
            seeddata_start,
            seeddata_test_offset,
        )
        safesave(
            fpath_datasets(dgp, dgpmeta),
            (;
                dgpmeta,
                datas,
                datas_test,
                ntrain,
                ntest,
                seeddata_start,
                seeddata_test_offset,
            ),
        )
        @info "✅ Wrote dataset to disk"
    end

    return nothing
end
