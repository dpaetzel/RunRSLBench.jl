using AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

using DrWatson

using StatsBase
using Distributions

include("plots.jl")

function doit()
    set_mytheme!()

    fig = Figure()
    ax = Axis(fig[1, 1])

    smax = 0.5

    for (; smin, a, b) in [
        (; smin=0.1, a=2.0, b=3.0),
        (; smin=0.1, a=3.0, b=2.0),
        (; smin=0.2, a=2.0, b=5.0),
        (; smin=0.3, a=5.0, b=5.0),
    ]
        X = LinRange(0.0, smax, 100)
        y = pdf(Beta(a, b), (X .- smin) ./ (smax - smin)) ./ (smax - smin)
        lines!(
            ax,
            X,
            y;
            label=LaTeXString(
                join(
                    [
                        prettyval(:spread_min, smin),
                        L"a=%$(convert(Int, a))",
                        L"b=%$(convert(Int, b))",
                    ],
                    ", ",
                ),
            ),
            cycle=Cycle([:color, :linestyle]; covary=true),
        )

        # Just a check whether the transformation was done correctly.
        # out = smin .+ rand(Beta(a, b), 1000) .* (smax - smin)
        # hist!(ax, out; normalization=:pdf)
    end
    fig[2, 1] = Legend(fig, ax; orientation=:horizontal, nbanks=2)
    display(fig)
    println()

    safesave(
        plotsdir("illustrations", "Benchmarks", "Method", "DistSpread.pdf"),
        fig,
    )

    return nothing
end
