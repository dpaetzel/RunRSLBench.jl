using DataFrames
using DataFramesMeta
using Distributions
using LandscapeSimple
using Random
using UnicodePlots

using RSLModels.Utils

function doit()
    DXs = [2, 3, 5]
    rates_coverage_min = [0.5f0, 0.8f0]
    iter =
        NamedTuple{(
            :DX,
            :rate_coverage_min,
        )}.(collect(Iterators.product(DXs, rates_coverage_min)),)

    hps_vary = (;
        # Mean cannot be 0 or 1 because those are degenerate cases of the distribution.
        mean_beta=mkscale_minmax(0.01f0, 0.99f0),
        # A variance of 0 is obviously not obtainable nor reasonable.
        # 1/12 is the largest possible variance which occurs at `alpha == beta == 1`.
        # var_beta=mkscale_minmax(1.0f-4, Float32(1 / 12)),
        # Rate of the variance (minimal/maximal values depend on the mean).
        rate_var_beta=mkscale_minmax(0.0f0, 1.0f0),
        spread_min=mkscale_minmax(0.0f0, 0.5f0),
    )
    rng = Random.Xoshiro(31)
    confs =
        [merge.(Ref(it), configurations(rng, hps_vary; m=3)) for it in iter]
    # Extract vector to dimension.
    confs = [
        confs[i, j][k] for i in axes(confs, 1), j in axes(confs, 2),
        k in 1:length(confs[1])
    ]

    df = DataFrame(confs)

    @transform! df @astable begin
        :var_beta = varfromrate.(:mean_beta, :rate_var_beta)
        :dist = fit_moments.(Beta, :mean_beta, :var_beta)
        :betastd = std.(:dist)
        :betamean = mean.(:dist)
    end

    X = LinRange(0, 1, 1000)
    for row in eachrow(df)
        display(scatterplot(X, pdf.(row.dist, X)))
        @show mean(row.dist)
        @show var(row.dist)
    end
end
