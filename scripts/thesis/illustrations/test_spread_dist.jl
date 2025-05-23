using DataFrames
using DataStructures
using DataFramesMeta
using DrWatson
using Distributions
using RSLModels.Utils

using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings
using RunRSLBench.Plots

iqr(arr) = quantile(arr, 0.75) - quantile(arr, 0.25)

"""
Draw `K` rules of dimension `DX`, compute mean volume of the three options.
"""
function drawmeanvols(K=10, DX=3)
    @warn "This analysis may not help b/c of the iterative process not being used"
    error("nope")
    K = 10
    sd = rand(Uniform(0.0, 0.5), DX, K)

    rs = rand(Uniform(0.0, 1.0), DX, K)
    smax = 0.5
    smin = rand(Uniform(0.0, smax), DX, K)
    sd2 = @. smin + rs * (smax - smin)

    mu = rand(Uniform(0.01, 0.99))
    rvar = rand(Uniform(0.0, 1.0))
    sigma2 = varfromrate(mu, rvar)
    rs = rand(fit_moments(Beta, mu, sigma2), DX, K)
    smax = 0.5
    smin = rand(Uniform(0.0, smax))
    sd3 = @. smin + rs * (smax - smin)

    mu = rand(Uniform(0.01, 0.99))
    rvar = rand(Uniform(0.0, 1.0))
    sigma2 = varfromrate(mu, rvar)
    rs = rand(fit_moments(Beta, mu, sigma2), DX, K)
    smax = 0.5
    smin = 0.0
    sd4 = @. smin + rs * (smax - smin)

    @warn "Note that changing rvar doesn't change the mean and we're only interested in the mean here"
    mu = rand(Uniform(0.01, 0.99))
    rvar = rand(Uniform(0.5, 1.0))
    sigma2 = varfromrate(mu, rvar)
    rs = rand(fit_moments(Beta, mu, sigma2), DX, K)
    smax = 0.5
    smin = 0.0
    sd5 = @. smin + rs * (smax - smin)

    vols = vec.(prod.([sd, sd2, sd3, sd4, sd5], dims=1))
    return OrderedDict(
        Symbol("Volume Mean") => (Dict(
            [
                :Usd,
                :Ur_Usmin,
                :Betar_Usmin,
                :Betar_nosmin,
                :Betar_nosmin_highvar,
            ] .=> mean.(vols),
        )),
        # "Volume Variance" =>
        #     (Dict([:Usd, :Ur_Usmin, :Betar_Usmin] .=> var.(vols))),
        # "Volume IQR" => (Dict([:Usd, :Ur_Usmin, :Betar_Usmin] .=> iqr.(vols))),
        Symbol("Volume 25% Quantile") => (Dict(
            [
                :Usd,
                :Ur_Usmin,
                :Betar_Usmin,
                :Betar_nosmin,
                :Betar_nosmin_highvar,
            ] .=> quantile.(vols, 0.25),
        )),
        Symbol("Volume 75% Quantile") => (Dict(
            [
                :Usd,
                :Ur_Usmin,
                :Betar_Usmin,
                :Betar_nosmin,
                :Betar_nosmin_highvar,
            ] .=> quantile.(vols, 0.75),
        )),
    )
end

function doit(ax, K=10, DX=3)
    _prettydict = [
        "Usd" => L"s_d \sim \mathcal{U}(0,\ 1)",
        "Ur_Usmin" => L"""
            s_d \sim s_{\min} + r_s (s_{\max} - s_{\min}),
            s_{\min} \sim r_s \sim \mathcal{U}(0,\ 1)
        """,
        # s_d \sim s_{\min} + r_s (s_{\max} - s_{\min}),
        "Betar_Usmin" => L"""
            s_d \sim -\!\!/\!/\!\!-,
            s_{\min} \sim \mathcal{U}(0,\ 1),
            r_s \sim \text{Beta}(\mu_s,\ \sigma^2_s)
        """,
        "Betar_nosmin" => L"""
            s_d \sim -\!\!/\!/\!\!-,
            s_{\min} = 0,
            r_s \sim \text{Beta}(\mu_s,\ \sigma^2_s)
        """,
        "Betar_nosmin_highvar" => L"""
            s_d \sim -\!\!/\!/\!\!-,
            s_{\min} = 0,
            r_s \sim \text{Beta}(\mu_s,\ ++\sigma^2_s)
        """,
    ]

    N = 10000

    draws = [drawmeanvols(K, DX) for _ in 1:N]

    df = DataFrame()
    for (idx, draw) in enumerate(draws)
        for measure in keys(draw)
            append!(
                df,
                Dict(:idx => idx, :measure => measure, draw[measure]...),
            )
        end
    end

    df = stack(
        df,
        collect(keys(first(values(draws[1]))));
        variable_name=:variant,
    )
    df = unstack(df, :measure, :value)

    grd = AOG.draw!(
        ax,
        AOG.data(df) *
        AOG.mapping(;
            color=:variant => AOG.renamer(_prettydict) => "Variant",
            linestyle=:variant => AOG.renamer(_prettydict) => "Variant",
        ) *
        (
            AOG.mapping("Volume Mean") * AOG.visual(ECDFPlot) +
            AOG.mapping("Volume 25% Quantile") *
            AOG.visual(ECDFPlot; alpha=0.4) +
            AOG.mapping("Volume 75% Quantile") *
            AOG.visual(ECDFPlot; alpha=0.4)
        );
    )

    return grd
end

function doall()
    set_mytheme!()

    fig = Figure(; size=(666, 444), figure_padding=(0, 10, 0, 0))

    axs = [
        Axis(
            fig[1, 1];
            # xautolimitmargin=(0.1f0, 0.07f0),
            title=latexstring(prettyval(:DX)(3), L",\ ", prettyval(:K)(10)),
        ),
        Axis(
            fig[1, 2];
            # xautolimitmargin=(0.1f0, 0.07f0),
            title=latexstring(prettyval(:DX)(7), L",\ ", prettyval(:K)(10)),
        ),
        Axis(
            fig[2, 1];
            # xautolimitmargin=(0.1f0, 0.07f0),
            title=latexstring(prettyval(:DX)(10), L",\ ", prettyval(:K)(20)),
            xlabel="Condition Volume",
            ylabel="Cumulative Probability",
        ),
    ]
    grd = doit(axs[1], 10, 3)
    grd = doit(axs[2], 10, 7)
    grd = doit(axs[3], 20, 10)

    AOG.legend!(
        fig[2, 2],
        grd;
        tellheight=false,
        tellwidth=false,
        halign=:center,
        valign=:bottom,
        framevisible=false,
    )

    display(fig)
    println()
    safesave(
        plotsdir(
            "illustrations",
            "Benchmarks",
            "Method",
            savename("SpreadDistVariants", (;), "pdf"),
        ),
        fig,
    )

    return nothing
end
