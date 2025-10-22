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

    # mg: Gaussian wiggle only
    # mc: Gaussian wiggle and copy
    if "mw" ∈ vardecoded
        mutate_rate_standard = 1.0
    elseif "mc" ∈ vardecoded
        # TODO Consider to tune this maybe?
        mutate_rate_standard = 0.9
    else
        throw(ArgumentError("no known rm/add mutation strength configured"))
    end

    init_rate_coverage_min = 0.8

    return (;
        n_iter=testonly ? 100 : 30000,
        size_pop,
        fiteval=:WeightedSumRelative,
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
        mutate_rate_standard,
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

function hpsvary(::Type{MGARegressor}, variant, hps_fixed, DX, N)
    vardecoded = split(variant, "-")
    return (;
        info=(;),
        hps_vary=merge(
            (;
                mutate_p_add=mkscale_log(1 / (hps_fixed.size_pop * 2), 1.0),
                mutate_p_rm=mkscale_log(1 / (hps_fixed.size_pop * 2), 1.0),
                # init_rate_coverage_min=mkscale_discrete([0.5, 0.8]),
                # `rate_wiggles=1` means on average mutate one float per rule set.
                mutate_rate_wiggles=mkscale_log(
                    1 / hps_fixed.size_pop,
                    2 * DX,
                ),
                # Std of bound mutation is rate_std * (xmax - xmin). This
                # probably should depend on dimensionality, thus the large
                # range.
                mutate_rate_std=mkscale_log(0.01, 0.5),
            ),
            # Do not vary recomb rate if recomb is disabled.
            "x0" ∈ vardecoded ? (;) :
            (; recomb_rate=mkscale_minmax(0.5, 1.0),),
            # Do not vary copying mutation rate if copying mutation is disabled.
            # This is a rate of `2 * DX * K` bounds to copy.
            "mw" ∈ vardecoded ? (;) :
            (; mutate_rate_copies=mkscale_log(0.05, 0.3),),
        ),
    )
end
