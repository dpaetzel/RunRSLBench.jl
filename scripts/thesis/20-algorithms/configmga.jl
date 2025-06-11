function hpsfixed(::Type{MGARegressor}, variant, N; testonly=false)
    size_pop = 32

    # xs: crossover spatial
    # xc: crossover cutsplice
    # x0: crossover disabled
    # sl: select lengthniching
    # st: select tournament
    vardecoded = split(variant, "-")
    if "xs" ∈ vardecoded
        recomb = :spatial
        # Gets overwritten in hpsvary.
        recomb_rate = 0.9
    elseif "xc" ∈ vardecoded
        recomb = :cutsplice
        # Gets overwritten in hpsvary.
        recomb_rate = 0.9
    elseif "x0" ∈ vardecoded
        # Unimportant what is set here, disable recomb by setting recomb rate to
        # 0.
        recomb = :spatial
        recomb_rate = 0.0
    else
        throw(ArgumentError("no known crossover configured"))
    end

    if "sl" ∈ vardecoded
        select = :lengthniching
    elseif "st" ∈ vardecoded
        select = :tournament
    else
        throw(ArgumentError("no known selection method configured"))
    end

    if "ml" ∈ vardecoded
        mutate_p_addrm = 1 / size_pop
    elseif "mh" ∈ vardecoded
        mutate_p_addrm = 8 / size_pop
    else
        throw(ArgumentError("no known rm/add mutation strength configured"))
    end

    return (;
        n_iter=testonly ? 100 : 2000,
        size_pop,
        fiteval=:NegAIC,
        x_min=0.0f0,
        x_max=1.0f0,
        nmatch_min=2,
        n_iter_earlystop=50,
        # init=:rejection means we only have to configure:
        # `size_pop, rate_max_per_k, length_min, length_max, rate_coverage_min,
        # x_min, x_max`.
        init=:rejection,
        init_rate_max_per_k=0.1,
        init_length_min=1,
        init_length_max=32,
        # Mutation.
        mutate_p_add=mutate_p_addrm,
        mutate_p_rm=mutate_p_addrm,
        # Recombination.
        recomb,
        recomb_rate,
        # Selection.
        select,
        # Defaults from the original length niching paper (which had a popsize
        # of 20):
        # select_width_window=7,
        # select_lambda_window=0.004,
        # select_size_tournament=4,
        select_width_window=7,
        # ryerkerk2020: An empirically determined decay factor λ of 0.004 is
        # used here. In the absence of further changes to best solution length,
        # this will decay |BG| to values less than 0.5 within several hundred
        # generations.
        # Note that ryerkerk2020 uses around 5000 generations which is kinda in
        # the same ballpark as the present config. The original value is
        # increased slightly to account for 2000<5000 (and make the window thus
        # slightly faster decay to values less than 0.5, returning to a neutral
        # position).
        select_lambda_window=0.006,
        select_size_tournament=4,
    )
end

function bias_factor_after(λ=0.004, niter=2000, bgstart=0)
    # [[bias_factor_after(λ, niter, 10) for λ in [0.002, 0.004, 0.006]] for
    # niter in (100:100:500)]
    bg = bgstart
    for _ in 1:niter
        bg = bg * exp(-λ * sqrt(abs(bg)))
    end
    return bg
end

function hpsvary(::Type{MGARegressor}, variant, hps_fixed, N)
    vardecoded = split(variant, "-")
    return if "x0" ∈ vardecoded
        # Do not vary recom rate.
        (;
            info=(;),
            hps_vary=(;
                init_rate_coverage_min=mkscale_discrete([0.5, 0.8]),
                # TODO Deduplicate branches using `merge(…)`
                # 32 is popsize. `rate_mut=1` means on average mutate one bound
                # per rule (per rule set in the population). 1/32 means one
                # bound within the entire population of rule sets.
                mutate_rate_mut=mkscale_minmax(Float32(1 / 32), 4.0f0),
                # Std of bound mutation is rate_std * (xmax - xmin). This
                # probably should depend on dimensionality, thus the large
                # range.
                mutate_rate_std=mkscale_minmax(0.01f0, 0.5f0),
            ),
        )
    else
        (;
            info=(;),
            hps_vary=(;
                init_rate_coverage_min=mkscale_discrete([0.5, 0.8]),
                recomb_rate=mkscale_minmax(0.5f0, 1.0f0),
                # 32 is popsize. `rate_mut=1` means on average mutate one bound
                # per rule (per rule set in the population). 1/32 means one
                # bound within the entire population of rule sets.
                mutate_rate_mut=mkscale_minmax(Float32(1 / 32), 4.0f0),
                # Std of bound mutation is rate_std * (xmax - xmin). This
                # probably should depend on dimensionality, thus the large
                # range.
                mutate_rate_std=mkscale_minmax(0.01f0, 0.5f0),
            ),
        )
    end
end

convergencescore(::MGARegressor, fitresult, report; rate::Real=0.2) =
    convergencescore(report.log_fitness_best; rate=rate)
