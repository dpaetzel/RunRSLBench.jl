include("_runprestudy.jl")

using CSV
using Dates
using Latexify
using RunRSLBench.HPO
using RunRSLBench.Utils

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

function analyse_MGA_fitness_variants(
    jids=vcat(739435:739439, 739908:739912);
    reload=false,
)
    set_mytheme!()

    urlmlf = if gethostname() == "anaxagoras" || gethostname() == "sokrates"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)

    mlfexp = getexperiment(mlf, "prestudy")

    df = DataFrame()
    for jid in jids
        fpath_cache = datadir(savename("checkMGAdurations", (; jid), "arrow"))
        if reload || !isfile(fpath_cache)
            @info "Results not cached (or reload requested), loading from MLflow …"
            df_ = Utils.searchrunsdf(
                mlf,
                mlfexp;
                filter="tags.status = \"usable\" " *
                       "AND params.algorithm = \"MGA\" " *
                       "AND attributes.run_name LIKE \"$jid\\_%\" " *
                       "AND attributes.status = \"FINISHED\"",
            )
            @rtransform! df_ :jid = jid
            @info "Serializing to $fpath_cache …"
            Arrow.write(fpath_cache, df_)
        else
            @info "Loading cached results for JobID=$jid …"
            df_ = DataFrame(Arrow.Table(fpath_cache))
        end

        append!(df, df_; cols=:union)
    end

    # Fix missings.
    @rtransform! df $"params.alg.mutate_p_copy" = ifelse(
        ismissing($"params.alg.mutate_p_copy"),
        MGARegressor().mutate_p_copy,
        $"params.alg.mutate_p_copy",
    )

    # Fix types. Unlikely to yield strange things but always check, e.g. by
    # `show(stdout, "text/plain", describe(df))`!
    mapcols!(MLFlowUtils.parseth, df)

    addhpoobj!(df)
    @transform! df :objective = disallowmissing(:objective)

    @info "Contrasting different runtimes for different fitness variants …"
    display(
        unstack(
            (@by df ["params.dgp.DX", "params.variant"] begin
                :μduration =
                    Dates.canonicalize.(
                        Millisecond.(
                            round.(Int, mean(Dates.value.($"duration")))
                        )
                    )
            end),
            "params.variant",
            :μduration,
        ),
    )

    # Strip fitness from variant name, will use dedicated fiteval column to
    # get it.
    @rtransform! df $"params.variant" = "*-" * $"params.variant"[4:end]

    label_fiteval = "Fitness Function"
    fig = Figure()
    grid = draw!(
        fig,
        data(df) *
        mapping(
            "params.variant" => "Algorithm Variant",
            :duration =>
                (x -> Dates.value(x) / 1000 / 60) => "Duration (min)";
            row="params.dgp.DX" => Plots.prettyval(:DX),
            dodge="params.alg.fixed.fiteval" =>
                Plots.pretty_nolatex => label_fiteval,
            color="params.alg.fixed.fiteval" =>
                Plots.pretty_nolatex => label_fiteval,
        ) *
        # AOG.histogram(; bins=30);
        visual(BoxPlot);
        facet=(; linkxaxes=:none),
    )
    legend!(
        fig[1, 1],
        grid;
        tellheight=false,
        tellwidth=false,
        halign=:left,
        valign=:top,
        margin=(10, 10, 10, 0),
    )
    display(fig)
    println()

    @info "Estimating total study runtime …"
    # Mean runtime of fs fitness.
    μ = Millisecond(
        round(
            Int,
            mean(
                Dates.value.(
                    (@rsubset df $"params.alg.fixed.fiteval" ==
                                 "WeightedSum").duration
                ),
            ),
        ),
    )
    μfa = Millisecond(
        round(
            Int,
            mean(
                Dates.value.(
                    (@rsubset df $"params.alg.fixed.fiteval" ==
                                 "NegAIC").duration
                ),
            ),
        ),
    )
    total(μ) =
        μ *
        # Number of DGPs.
        160 *
        # Number of datasets.
        # 3 *
        1 *
        # Number of repeats.
        3 *
        # Number of variants.
        5 *
        # Number of configs to test.
        64 /
        # Parallelization factor. (Actually 48 but I gotta leave space for
        # others.)
        32
    @info "Assuming mean of selected DX∈{5,8} is similar to mean of " *
          "DX∈{2,5,8,11}, roughly extrapolated total runtime of fs variant: " *
          "$(Dates.canonicalize(total(μ)))."
    @info "Assuming mean of selected DX∈{5,8} is similar to mean of " *
          "DX∈{2,5,8,11}, roughly extrapolated total runtime of fa variant: " *
          "$(Dates.canonicalize(total(μfa)))."

    for what in [
        :objective,
        "metrics.absolute_error.mean.holdout_mean",
        "metrics.convscore",
        "metrics.nrules_incldefault",
        "metrics.dissimilarity",
    ]
        fig = Figure()
        grid = draw!(
            fig,
            data(df) *
            mapping(
                "params.variant" => "Algorithm Variant",
                what;
                row="params.dgp.DX" => Plots.prettyval(:DX),
                dodge="params.alg.fixed.fiteval" =>
                    Plots.pretty_nolatex => label_fiteval,
                color="params.alg.fixed.fiteval" =>
                    Plots.pretty_nolatex => label_fiteval,
            ) *
            # AOG.histogram(; bins=30);
            visual(BoxPlot);
            facet=(; linkxaxes=:none),
        )
        legend!(
            fig[1, 1],
            grid;
            tellheight=false,
            tellwidth=false,
            halign=:left,
            valign=:top,
            margin=(10, 10, 10, 0),
        )
        display(fig)
        println()
    end

    @chain df begin
        @groupby ["params.dgp.DX", "params.alg.fixed.fiteval"]
        @combine :cor_finalK_duration = corspearman(
            $"metrics.nrules_incldefault",
            Dates.value.($"duration"),
        )
    end

    @chain df begin
        @groupby ["params.dgp.DX", "params.alg.fixed.fiteval"]
        @combine :cor_dgpK_finalK =
            corspearman($"params.dgp.K", $"metrics.nrules_incldefault")
    end

    # For more straightforward grids in AOG plots. Don't need it rn.
    add_dgpidx!(df)

    let _df = df, df = best_config_changed_by_variant(df)
        layers =
            AOG.data(df) *
            AOG.mapping(
                "idx_dgp",
                "rate_different_winner";
                row="params.dgp.DX" => Plots.prettyval(:DX),
                col="params.dgp.K" => Plots.prettyval(:K),
            ) *
            visual(BarPlot)
        fig = draw(layers)
        display(fig)
        println()

        layers =
            AOG.data(df) *
            AOG.mapping(
                "idx_dgp",
                "agreement_best5";
                row="params.dgp.DX" => Plots.prettyval(:DX),
                col="params.dgp.K" => Plots.prettyval(:K),
            ) *
            visual(BarPlot)
        fig = draw(layers)
        display(fig)
        println()
    end

    return nothing
end

groupby_algvar = ["params.algorithm", "params.variant"]

groupby_dgp = [
    # Keep these.
    "params.dgp.DX",
    "params.dgp.K",
    "params.dgp.rate_coverage_min",
    "params.study.ndatasets",
    "params.study.nreps",
    # Group by these.
    "params.dgp.sha_condset",
    "params.dgp.seeddgp",
]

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

# TODO Extract this to analyse_prestudy.jl
"""
For each DGP × training dataset seed × restart, look at best config (by index)
agreement across MGA variants.

There are two things computed: the rate of agreement on the winning config and
the size of the intersection of the 5 (5 variants) vectors of top-5 config
indices. If the latter is 0 then no agreement at all and if it's 5 it means that
all 5 variants have the same top-5 (albeit possibly in different order). This is
simply divided by 5 then to get something in [0, 1] (1 meaning full agreement).
"""
function best_config_changed_by_variant(df)
    return @chain df begin
        # Very important as otherwise Kendall's τ etc. don't make sense.
        @orderby $"params.idxconfig"

        # TODO Consider to compare top 10% or something instead of only best

        # 1st pass: Compute best config per variant.
        @groupby vcat(
            groupby_dgp,
            [
                "idx_dgp",
                "params.algorithm",
                "params.run.idx_rep",
                "params.run.seedtrain",
                # DO in the first pass group by "variant" to compute the best
                # config for this.
                "params.variant",
            ],
        )
        @aside @assert all(combine(_, nrow).nrow .> 0)
        @combine begin
            $"idxconfig.best" = $"params.idxconfig"[argmin($"objective")]
            $"idxconfig.best5" = Ref(
                $"params.idxconfig"[partialsortperm($"objective", 1:5)[1:5]],
            )
        end

        # 2nd pass: Do NOT group by variant now to be able to combine across
        # variants.
        @groupby vcat(
            groupby_dgp,
            [
                "idx_dgp",
                "params.algorithm",
                "params.run.idx_rep",
                "params.run.seedtrain",
            ],
        )
        # DataFrameMeta's @astable makes it possible that
        # intermediate results can be used within the same begin…end
        # block.
        @combine @astable begin
            # Some runs may still be missing, let's be sure. Note
            # that this does not do extensive checking (but only
            # checks cases where at least one run exists), use
            # checkprestudy.jl for more extensive checking.
            $"nvariants_actual" = length($"params.variant")
            # Maximum number of pairwise comparisons for this number of
            # variants.
            $"npairs_total" = binomial.($"nvariants_actual", 2)
            # Count how often each config was the best.
            $"counts_idxconfig_best" = countmap($"idxconfig.best")
            $"npairs_same_winner" =
                sum(binomial.(values($"counts_idxconfig_best"), 2))
            $"npairs_different_winner" =
                $"npairs_total" .- $"npairs_same_winner"
            $"rate_different_winner" =
                $"npairs_different_winner" ./ $"npairs_total"

            # Number of top-5 configs (by index) shared between variants.
            $"shared_best5" = Ref(reduce(intersect, $"idxconfig.best5"))
            $"n_shared_best5" = length(getindex($"shared_best5"))
            $"agreement_best5" = $"n_shared_best5" ./ 5
        end
    end
end

if !isinteractive()
    doit(; reload=true)
end
