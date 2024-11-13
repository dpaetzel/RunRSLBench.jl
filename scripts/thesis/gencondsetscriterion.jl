"""
Defines when we can consider that we have sampled enough for some combination of
`DX` and `rate_coverage_min`.

Returns a pair of a Boolean (indicating whether we sampled enough) and a string
information message meant to help with tracking progress.
"""
function sampledenough(df; n_iter_max=nothing)
    if !isnothing(n_iter_max)
        if nrow(df) >= n_iter_max
            return (
                true,
                "Sampled n_iter_max=$n_iter_max times but stopping " *
                "criteria may still not yet be fulfilled",
            )
        end
    end

    # Never consider condsets that do not meet the coverage condition.
    df = @subset df :rate_coverage .>= :rate_coverage_min

    Ks = [1, 2, 4, 9, 20]

    # Minimum number to generate for each `K` before doing any check (esp.
    # important for the `rate_overlap` tail check).
    countperk_cond = 30

    # Tail check parameters.
    tails = 0.05
    countpertail_cond = 3

    for K in Ks
        df_ = @subset df :K .== K
        if nrow(df_) < countperk_cond
            return (
                false,
                "Missing $(countperk_cond - nrow(df_))/$countperk_cond " *
                "samples for K=$K …",
            )
        end

        # Quantile-based tail count of overlap rate (overlap is 0 if `K==1`,
        # tail checks are thus not necessary in that case).
        if K > 1
            rates_overlap = df_.rate_overlap
            quantlower = quantile(rates_overlap, tails)
            quantupper = quantile(rates_overlap, 1 - tails)

            count_lowertail = count(rates_overlap .<= quantlower)
            count_uppertail = count(rates_overlap .>= quantupper)
            if count_lowertail < countpertail_cond
                return (
                    false,
                    "Missing " *
                    "$(countpertail_cond - count_lowertail)/" *
                    "$countpertail_cond " *
                    "samples from the lower tail for K=$K …",
                )
            end
            if count_uppertail < countpertail_cond
                return (
                    false,
                    "Missing " *
                    "$(countpertail_cond - count_uppertail)/$countpertail_cond " *
                    "samples from the upper tail for K=$K …",
                )
            end
        end
    end

    # Super ugly but at least it's type stable?
    return (true, "")
end
