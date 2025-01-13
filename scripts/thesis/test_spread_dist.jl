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

    vols = vec.(prod.([sd, sd2, sd3], dims=1))
    return OrderedDict(
        Symbol("Volume Mean") =>
            (Dict([:Usd, :Ur_Usmin, :Betar_Usmin] .=> mean.(vols))),
        # "Volume Variance" =>
        #     (Dict([:Usd, :Ur_Usmin, :Betar_Usmin] .=> var.(vols))),
        # "Volume IQR" => (Dict([:Usd, :Ur_Usmin, :Betar_Usmin] .=> iqr.(vols))),
        Symbol("Volume 25% Quantile") =>
            (Dict([:Usd, :Ur_Usmin, :Betar_Usmin] .=> quantile.(vols, 0.25))),
        Symbol("Volume 75% Quantile") =>
            (Dict([:Usd, :Ur_Usmin, :Betar_Usmin] .=> quantile.(vols, 0.75))),
    )
end

function doit(K=10, DX=3)
    _prettydict = [
        "Usd" => L"s_d \sim U(0,\ 1)",
        "Ur_Usmin" =>
            L"s_d \sim s_{\min} + r_s (s_{\max} - s_{\min}),\ s_{\min} \sim r_s \sim U(0,\ 1)",
        "Betar_Usmin" =>
            L"s_d \sim s_{\min} + r_s (s_{\max} - s_{\min}),\ s_{\min} \sim U(0,\ 1),\ r_s \sim \text{Beta}(\mu_s,\ \sigma^2_s), …",
    ]

    println()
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

    fig = Figure()
    ax = Axis(
        fig[1, 1];
        xlabel="Condition Volume",
        ylabel="Cumulative Probability",
        xautolimitmargin=(0.05f0, 0.07f0),
    )
    grd = draw!(
        ax,
        data(df) *
        mapping(;
            color=:variant => renamer(_prettydict) => "Variant",
            linestyle=:variant => renamer(_prettydict) => "Variant",
        ) *
        (
            mapping("Volume Mean") * visual(ECDFPlot) +
            mapping("Volume 25% Quantile") * visual(ECDFPlot; alpha=0.4) +
            mapping("Volume 75% Quantile") * visual(ECDFPlot; alpha=0.4)
        );
    )
    legend!(
        fig[1, 1],
        grd;
        tellheight=false,
        tellwidth=false,
        halign=:right,
        valign=:bottom,
    )

    display(fig)

    safesave(
        plotsdir(
            "illustrations",
            "Benchmarks",
            "Method",
            savename("SpreadDistVariants", (; DX, K), "pdf"),
        ),
        fig,
    )

    println()

    return nothing
end

function doit_deprecated()
    set_mytheme!()

    N = 10000
    sd = rand(Uniform(0.0, 0.5), N)

    rs = rand(Uniform(0.0, 1.0), N)
    smax = 0.5
    smin = rand(Uniform(0.0, smax), N)
    sd2 = @. smin + rs * (smax - smin)

    means = rand(Uniform(0.01, 0.99), N)
    rvar = rand(Uniform(0.0, 1.0), N)
    vars = varfromrate.(means, rvar)
    rs = rand.(fit_moments.(Beta, means, vars))
    smax = 0.5
    smin = rand(Uniform(0.0, smax), N)
    sd3 = @. smin + rs * (smax - smin)

    fig = Figure()
    ax = Axis(fig[1, 1])
    # args_cycle = (; cycle=Cycle([:color]; covary=true))
    args_cycle = (; cycle=:color)
    args_cycle = (;)
    ecdfplot!(
        ax,
        sd;
        label=L"s_d \sim U(0,\ 1)",
        color=1,
        colormap=Makie.wong_colors(),
        colorrange=(1, 7),
    )
    ecdfplot!(
        ax,
        sd2;
        label=L"s_d \sim s_{\min} + r_s (s_{\max} - s_{\min}),\ r_s \sim s_{\min} \sim U(0,\ 1)",
        color=2,
        colormap=Makie.wong_colors(),
        colorrange=(1, 7),
    )
    ecdfplot!(
        ax,
        sd3;
        label=L"\text{\"}\ \text{but}\ r_s \sim Beta(\mu,\ \sigma^2)\ \text{with minor restrictions on } \mu,\ \sigma^2",
        color=3,
        colormap=Makie.wong_colors(),
        colorrange=(1, 7),
    )
    axislegend(ax; position=:lt)
    display(current_figure())

    return nothing
end
