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

    counts = let df = @chain df begin
            @subset :K .∈ Ref(Ks)
            @groupby :K
            combine(_, nrow)
        end
        # counts = Dict(Ks .=> something.([findfirst(==(K), df.K) for K in Ks], 0))
        Ktonrow = Dict(row.K => row.nrow for row in eachrow(df))
        Dict(K => get(Ktonrow, K, 0) for K in Ks)
    end
    enoughs = Dict(K => v >= countperk_cond for (K, v) in counts)

    return (enoughs, counts)
end
