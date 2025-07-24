include("_runprestudy.jl")

function doit(fnames::Vector{String}; reload=false)
    jobids = []
    for fname in fnames
        @info "Extracting JobIDs from $fname …"
        for line in eachline(fname)
            algorithm, variant, jobid = split(line, ',')
            push!(jobids, (; jobid, algorithm, variant))
        end
    end
    return doit_jobids(jobids; reload)
end

function doit_jobids(jobids; reload=false)
    urlmlf = if gethostname() == "anaxagoras" || gethostname() == "sokrates"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    check_run_count(mlf, jobids)

    return nothing
end

"""
Check whether all algorithms in `jobids` were run as often as intended.

`jobids` is a vector of named tuples with fields `jobid`, `algorithm`,
`variant`.
"""
function check_run_count(mlf, jobids; reload=false)
    dfdgps, git_dgps = prestudy_dgps()
    @select! dfdgps Cols(["sha", "seeddgp", "ndatasets", "nreps"])

    # Number of configs per alg in prestudy.
    nconfigs = 2^m_prestudy

    for (; jobid, algorithm, variant) in jobids
        (; mlfruns, df) =
            loadorfetchdata(mlf, jobid; expname="prestudy", reload=reload)

        # NOTE The `@error … continue` is probably an antipattern but this is
        # just a quick (but thourough) test, so idc rn.

        # NOTE These checks build upon each other (i.e. if the first fails, the
        # next may *not* fail because it assumes that the first went through).

        # Check whether any run was performed so far.
        if isempty(df)
            @error "$algorithm.$variant was not run at all so far"
            continue
        end

        # This is a helpful transformation (but only works after `!isempty(df)`).
        @transform! df $"params.dgp.seeddgp" =
            parse.(Int, $"params.dgp.seeddgp")

        # Check whether all DGPs were used in the runs. This is then assumed for
        # the remaining checks.
        #
        # `unique` operates on rows.
        dfunique = unique(@select df begin
            :sha = $"params.dgp.sha_condset"
            :seeddgp = $"params.dgp.seeddgp"
        end)
        @rtransform! dfdgps :used =
            (; sha=$"sha", seeddgp=$"seeddgp") ∈ eachrow(dfunique)
        if any(.!dfdgps.used)
            @error "$algorithm.$variant was not run on all DGPs:"
            display(dfdgps)
            continue
        end

        # Check whether, acc. to `idxconfig`, enough configs were considered for
        # this algorithm on each DGP (this trusts that if `idxconfig` differs,
        # the configs truly differ which is true since the code iterating over
        # configs uses `for (idxconfig, config) in enumerate(configs)`).
        dfcounts = @by df ["params.dgp.sha_condset", "params.dgp.seeddgp"] begin
            :nconfigs = length(unique($"params.idxconfig"))
        end
        if !all(dfcounts.nconfigs .== nconfigs)
            @error "$algorithm.$variant was not run with " *
                   "nconfigs=$nconfigs different configs:"
            display(dfcounts[dfcounts.nconfigs .!= nconfigs, :])
            continue
        end

        # Check whether each config was run the specified number of times.
        dfcounts = @by df [
            "params.dgp.sha_condset",
            "params.dgp.seeddgp",
            "params.idxconfig",
        ] begin
            :nruns = length(:run_id)
        end
        dfjoin = innerjoin(
            dfdgps,
            dfcounts;
            on=[
                "sha" => "params.dgp.sha_condset",
                "seeddgp" => "params.dgp.seeddgp",
            ],
        )
        if !all(dfjoin.ndatasets .* dfjoin.nreps .== dfjoin.nruns)
            @error "Some configs of $algorithm.$variant were not run often " *
                   "enough:"
            display(
                dfjoin[dfjoin.ndatasets .* dfjoin.nreps .!= dfjoin.nruns, :],
            )
            continue
        end
    end
    return nothing
end
