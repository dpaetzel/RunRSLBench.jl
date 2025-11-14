function hpsfixed(::Type{MGARegressor}, variant, N, DX; testonly=false)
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
        # Recomb type unimportant, recomb is disabled by 0 recomb rate.
        recomb = :spatial
        recomb_rate = 0.0
    else
        throw(ArgumentError("no known crossover configured"))
    end

    # Length niching takes a longer time and preliminary experiments say that it
    # interacts not-so-great with the improved fitness scheme.
    # if "sl" ∈ vardecoded
    #     select = :lengthniching
    if "st" ∈ vardecoded
        select = :tournament
    else
        throw(ArgumentError("no known selection method configured"))
    end

    # mg: Gaussian wiggle enabled
    # mc: Gaussian wiggle and copy enabled
    if "mw" ∈ vardecoded
        mutate_p_copy = 0.0
    elseif "mc" ∈ vardecoded
        # Value unimportant since it gets overwritten.
        mutate_p_copy = 0.01
    else
        throw(ArgumentError("no known rm/add mutation strength configured"))
    end

    # fs: WeightedSumRelative fitness
    # fa: AICc fitness
    if "fs" ∈ vardecoded
        fiteval = :WeightedSum
    elseif "fa" ∈ vardecoded
        fiteval = :NegAIC
    else
        throw(ArgumentError("no known fitness function configured"))
    end

    init_rate_coverage_min = 0.8

    return (;
        n_iter=testonly ? 100 : 30000,
        size_pop,
        fiteval,
        x_min=0.0,
        x_max=1.0,
        nmatch_min=2,
        # init=:rejection means we only have to configure:
        # `size_pop, rate_max_per_k, length_min, length_max, rate_coverage_min,
        # x_min, x_max, mean_beta_min, mean_beta_max, rate_var_beta_min,
        # rate_var_beta_max`.
        init=:rejection,
        init_rate_max_per_k=0.1,
        init_length_min=1,
        init_length_max=32,
        init_rate_coverage_min,
        # These seem to me to be sensible defaults but they should probably
        # count as informed (albeit that informedness may not help much).
        # init_mean_beta_min=0.01,
        # Rough, simple rule from visual inspection.
        init_mean_beta_min=max(
            0.01,
            1 - 1 / DX * (1 / init_rate_coverage_min * 1.5),
        ),
        init_mean_beta_max=0.99,
        init_rate_var_beta_min=0.0,
        init_rate_var_beta_max=1.0,
        # Mutation.
        # mutate_p_struct vary
        mutate_p_copy,
        # `mutate_rate_wiggles::Float64`: Rate of Gaussian wiggle condition
        # parameter mutation in units of `1.0 / (2 * DX * length(genotype))`.
        # `mutate_rate_wiggles==1.0` corresponds to on average mutating a single
        # dimension of a single condition (i.e. a single float).
        mutate_rate_wiggles=1.0,
        # mutate_rate_std_wiggles vary
        # mutate_ncopies vary
        mutate_p_add=0.5,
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
        # Early stopping parameters.
        width_window_convergence_check=3000,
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

function hpsvary(::Type{MGARegressor}, variant, hps_fixed, DX, N)
    vardecoded = split(variant, "-")
    return (;
        info=(;),
        hps_vary=merge(
            (;
                mutate_p_struct=mkscale_minmax(0.05, 0.3),
                # Std of bound mutation is rate_std * (xmax - xmin). This
                # probably should depend on dimensionality, thus the large
                # range and log scale. A std of 0.15 means that 50% of mutation
                # steps are greater than 0.10 as can be checked by
                #
                # median(abs.(rand(Normal(0, 0.15), 100000)))
                #
                # A std of 0.0001 means that 50% of mutation steps are smaller
                # than ~6e-5.
                mutate_rate_std_wiggles=mkscale_log(0.0001, 0.15),
            ),
            # Do not vary recomb rate if recomb is disabled.
            "x0" ∈ vardecoded ? (;) :
            (; recomb_rate=mkscale_minmax(0.5, 1.0),),
            # Do not vary copying mutation rate if copying mutation is disabled.
            # This is a rate of `2 * DX * K` bounds to copy.
            "mw" ∈ vardecoded ? (;) :
            (;
                mutate_p_copy=mkscale_log(0.01, 0.3),
                mutate_ncopies=mkscale_discrete([1, 2, 3]),
            ),
        ),
    )
end
