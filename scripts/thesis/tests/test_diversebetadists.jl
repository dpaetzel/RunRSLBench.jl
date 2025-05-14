using DataFrames
using DataFramesMeta
using Distributions
using LandscapeSimple
using Random
using CairoMakie

using RSLModels.Utils

function doit()
    @warn "Doesn't make much sense to set DX and rates_coverage_min b/c only a single dimension is drawn independently and often"
    error("nope")
    DXs = [2, 3, 5]
    rates_coverage_min = [0.5f0, 0.8f0]
    iter =
        NamedTuple{(
            :DX,
            :rate_coverage_min,
        )}.(collect(Iterators.product(DXs, rates_coverage_min)),)

    for rate_var_beta_min in [0.0f0, 0.2f0, 0.4f0]
        hps_vary = (;
            # Mean cannot be 0 or 1 because those are degenerate cases of the distribution.
            mean_beta=mkscale_minmax(0.01f0, 0.99f0),
            # A variance of 0 is obviously not obtainable nor reasonable.
            # 1/12 is the largest possible variance which occurs at `alpha == beta == 1`.
            # var_beta=mkscale_minmax(1.0f-4, Float32(1 / 12)),
            # Rate of the variance (minimal/maximal values depend on the mean).
            rate_var_beta=mkscale_minmax(rate_var_beta_min, 1.0f0),
        )
        rng = Random.Xoshiro(31)
        confs = [
            merge.(Ref(it), configurations(rng, hps_vary; m=3)) for it in iter
        ]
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

        X = LinRange(0, 1, 200)
        colors = Makie.wong_colors()
        fig = Figure(; title="rate_var_beta_min=$rate_var_beta_min")
        for (idx_DX, DX) in enumerate(sort(unique(df.DX)))
            for (idx_rcm, rcm) in enumerate(sort(unique(df.rate_coverage_min)))
                ax = Axis(fig[idx_rcm, idx_DX])
                let df = @subset df :DX .== DX .&& :rate_coverage_min .== rcm
                    for row in eachrow(df)
                        lines!(ax, X, pdf.(row.dist, X); color=colors[1])
                        # @show mean(row.dist)
                        # @show var(row.dist)
                    end
                end
            end
            Label(fig[0, idx_DX], prettyval(:DX)(DX); tellwidth=false)
        end
        for (idx_rcm, rcm) in enumerate(sort(unique(df.rate_coverage_min)))
            Label(
                fig[idx_rcm, 0],
                prettyval(:rate_coverage_min)(rcm);
                tellheight=false,
                rotation=pi / 2,
            )
        end
        display(fig)
        println()
    end
    return nothing
end
