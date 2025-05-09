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
    countperk_cond = 100

    for K in Ks
        df_ = @subset df :K .== K
        if nrow(df_) < countperk_cond
            return (
                false,
                "Missing $(countperk_cond - nrow(df_))/$countperk_cond " *
                "samples for K=$K …",
            )
        end
    end

    # Super ugly but at least it's type stable?
    return (true, "")
end
