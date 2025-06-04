using AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

using DrWatson

using StatsBase
using Distributions

using RunRSLBench.Plots

function doit()
    set_mytheme!()

    fig = Figure()
    ax = Axis(
        fig[1, 1];
        xlabel=LaTeXString("Spread " * pretty(:spread_d)),
        ylabel=LaTeXString("Density"),
        yticksvisible=false,
        yticklabelsvisible=false,
        yautolimitmargin=(0.05, 0.05),
        width=200, height=200
    )

    smin = 0.0
    smax = 0.5

    for (; a, b) in [
        (; a=3.0, b=3.0),
        (; a=2.0, b=4.0),
        (; a=3.0, b=1.0),
        (; a=15.0, b=5.0),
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
                        # prettyval(:spread_min, smin),
                        L"\alpha_s=%$(convert(Int, a))",
                        L"\beta_s=%$(convert(Int, b))",
                    ],
                    ", ",
                ),
            ),
            linewidth=2,
            cycle=Cycle([:color, :linestyle]; covary=true),
        )

        # Just a check whether the transformation was done correctly.
        # out = smin .+ rand(Beta(a, b), 1000) .* (smax - smin)
        # hist!(ax, out; normalization=:pdf)
    end
    # axislegend(ax; orientation=:horizontal, nbanks=2, position=(0.1, 1))
    Legend(fig[1,2], ax)

    resize_to_layout!(fig)

    display(fig)
    println()

    safesave(
        plotsdir("illustrations", "Benchmarks", "Method", "DistSpread.pdf"),
        fig,
    )


    return nothing
end
