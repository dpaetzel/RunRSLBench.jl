include("_runprestudy.jl")

using CSV
using Dates
using Latexify

function doit(; reload=false)
    urlmlf = if gethostname() == "anaxagoras" || gethostname() == "sokrates"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    reloaded = false
    check_run_count(mlf; reload=reload ? !reloaded : false)
    reloaded = true

    estimate_eta(mlf; reload=reload ? !reloaded : false)

    return nothing
end

function checkMGAdurations(jid=733826)
    urlmlf = if gethostname() == "anaxagoras" || gethostname() == "sokrates"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    mlfexp = getexperiment(mlf, "prestudy")
    df = Utils.searchrunsdf(
        mlf,
        mlfexp;
        filter="tags.status = \"pending\" " *
               "AND params.algorithm = \"MGA\" " *
               "AND attributes.run_name LIKE \"$jid\\_%\" " *
               "AND attributes.status = \"FINISHED\"",
    )

    display(
        @by df ["params.dgp.DX"] begin
            :μduration =
                Dates.canonicalize.(
                    Millisecond.(round.(Int, mean(Dates.value.($"duration"))))
                )
        end
    )

    fig = draw(
        data(df) *
        mapping(
            :duration =>
                (x -> Dates.value(x) / 1000 / 60) => "Duration (min)";
            col="params.dgp.DX" => nonnumeric,
        ) *
        AOG.histogram(; bins=30);
        facet=(; linkxaxes=:none),
    )
    display(fig)
    println()

    return nothing
end

"""
Check whether all algorithms variants (defined by `prestudy.csv`) were run as
often as intended (i.e. as defined `_runprestudy.jl`).
"""
function check_run_count(mlf; reload=false)
    dfdgps, git_dgps = prestudy_dgps()
    @select! dfdgps Cols(["sha", "seeddgp", "ndatasets", "nreps"])

    df = loadorfetchusable(mlf, "prestudy"; reload=reload)

    dfvariants =
        DataFrame(CSV.File("scripts/thesis/20-algorithms/prestudy.csv"))

    # Number of configs per alg in prestudy.
    nconfigs = 2^m_prestudy

    for (; algorithm, variant) in eachrow(dfvariants)

        # NOTE The `@error … continue` is probably an antipattern but this is
        # just a quick (but thourough) test, so idc rn.

        # NOTE These checks build upon each other (i.e. if the first fails, the
        # next may *not* fail because it assumes that the first went through).

        let df = @rsubset df $"params.algorithm" == algorithm &&
                        $"params.variant" == variant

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

            # Check whether, acc. to `idxconfig`, the correct number of configs
            # was considered for this algorithm on each DGP (this trusts that
            # if `idxconfig` differs, the configs truly differ which is true
            # since the code iterating over configs uses `for (idxconfig,
            # config) in enumerate(configs)`).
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
                       "enough or too often:"
                display(
                    dfjoin[
                        dfjoin.ndatasets .* dfjoin.nreps .!= dfjoin.nruns,
                        :,
                    ],
                )
                continue
            end
        end
    end
    return nothing
end

function estimate_eta(mlf; reload=false)
    dfdgps, git_dgps = prestudy_dgps()
    @transform! dfdgps :N = get.(Ref(Models.Ns_precomputed_small), :DX, 0)
    @select! dfdgps Cols(["sha", "seeddgp", "N", "ndatasets", "nreps"])

    df = loadorfetchusable(mlf, "prestudy"; reload=reload)

    dfvariants =
        DataFrame(CSV.File("scripts/thesis/20-algorithms/prestudy.csv"))

    # Number of configs per alg in prestudy.
    nconfigs = 2^m_prestudy

    # Compute number of total runs per algorithm per N.
    # nruns_total = sum(dfdgps.ndatasets .* dfdgps.nreps) * nconfigs
    uiae = @by dfdgps :N begin
        :nruns_total = sum(:ndatasets .* :nreps) * nconfigs
    end
    nruns_total = Dict(uiae.N .=> uiae.nruns_total)

    durations = []
    unstarted = []
    for (; algorithm, variant) in eachrow(dfvariants)
        let df = @rsubset df $"params.algorithm" == algorithm &&
                        $"params.variant" == variant
            if isempty(df)
                push!(unstarted, (; algorithm, variant))
            else

                # Sanity check whether all runs are really "FINISHED".
                @assert all(getproperty.(df.status, :status) .== "FINISHED")

                @rtransform! df $"params.study.N" =
                    parse(Int, $"params.study.N")

                # Makes all the computations much simpler. Everything is in
                # milliseconds.
                @info "Everything is in milliseconds now."
                @rtransform! df :duration = Dates.toms(:duration)

                for N in unique(df.var"params.study.N")
                    let df = @rsubset df $"params.study.N" == N

                        # Check how many finished runs there are.
                        nruns = nrow(df)

                        # Check how long those reps took.
                        duration = sum(df.duration)

                        # Compute estimate of total duration. Note that if `nruns == 0` then
                        # this results in `Inf`.
                        #
                        # nruns / nruns_total = duration / duration_total_est
                        # duration_total_est * nruns / nruns_total = duration
                        duration_total_est = duration * nruns_total[N] / nruns

                        # Compute estimate of remaining duration.
                        duration_rem_est = duration_total_est - duration

                        # Assumes independence and approximate normality of per-run
                        # durations. If those fail (e.g. heavy tails or time trends), the SE
                        # is misleading and a bootstrap or percentile interval would be more
                        # appropriate.
                        se =
                            std(df.duration) / sqrt(nruns) *
                            (nruns_total[N] - nruns)

                        # Computed bootstrapped CIs. Sample 1000 instance of “remaining run
                        # times” from the run times that I have.
                        B = 1000
                        samples = [
                            sum(
                                sample(
                                    df.duration,
                                    nruns_total[N] - nruns;
                                    replace=true,
                                ),
                            ) for _ in 1:B
                        ]
                        duration_rem_lo, duration_rem_hi =
                            quantile(samples, [0.025, 0.975])

                        push!(
                            durations,
                            (;
                                algorithm,
                                variant,
                                N,
                                nruns_total=nruns_total[N],
                                nruns,
                                duration_total_est,
                                duration_rem_est,
                                se,
                                duration_rem_lo,
                                duration_rem_hi,
                            ),
                        )
                    end
                end
            end
        end
    end

    df = DataFrame(durations)
    dfunstarted = DataFrame(unstarted)

    # cm = (canonicalize ∘ Millisecond ∘ round)
    cm = ((x -> round(x, Dates.Day)) ∘ Millisecond ∘ round)
    @chain df begin
        @select! Not(:se)
        @rtransform! begin
            :duration_per_run_est =
                cm(:duration_total_est / get.(Ref(nruns_total), :N, Inf))
            :duration_total_est = cm(:duration_total_est)
            :duration_rem_est = cm(:duration_rem_est)
            :duration_rem_lo = cm(:duration_rem_lo)
            :duration_rem_hi = cm(:duration_rem_hi)
        end
    end

    @info "Duration estimates (copyable):"
    latexify(LaTeXString.(string.(df)); env=:mdtable) |> print
    @info "Duration estimates:"
    display(df)
    @info "Unstarted runs:"
    display(dfunstarted)

    return nothing
end

function alljobs(mlf, jobids; reload=false)
    dfall = DataFrame()
    for (; jobid, algorithm, variant) in jobids
        (; mlfruns, df) =
            loadorfetchdata(mlf, jobid; expname="prestudy", reload=reload)
        append!(dfall, df; cols=:union)
    end
    return dfall
end

function estimate_mean_concurrency(df)
    events = vcat(
        [(row.start_time, +1) for row in eachrow(df)]...,
        [(row.end_time, -1) for row in eachrow(df)]...,
    )
    # Sort events by time
    sort!(events; by=first)

    current = 0
    last_time = events[1][1]
    weighted_sum = 0.0
    total_time = 0.0

    for (time, delta) in events
        Δt = Dates.toms(time - last_time)
        weighted_sum += current * Δt
        total_time += Δt
        current += delta
        last_time = time
    end

    return weighted_sum / total_time
end

if !isinteractive()
    doit(; reload=true)
end
