using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings
using PlotUtils
using Random

using RunRSLBench.Plots
using RunRSLBench.Experiments
using RSLModels.Models

"""
Plot slices through p(x, y).

Keep all but one dimension constant (see intercepts below, right now all
intercepts are always the same since using all combinations explodes). Then vary
that one dimension (in [0, 1]) and plot the output distribution mean and
variance. Also, draw npoints points to illustrate variation a bit better.

Maybe aka partial dependence plots (in ML)?

Maybe aka marginal or slice plots (math/potimization)?

Will probably not get much better than a faceted grid.
"""
function doit()
    for idx in 1:200
        set_mytheme!()

        rng = Random.Xoshiro(2)

        dfdgp, gitdgps = getdgps()

        dgp, dgpmeta = loaddgp(dfdgp[idx, :], gitdgps)
        # datas = loadtrainingdata(dgp, dgpmeta)
        # data = datas[100]
        # (; X, y) = data

        npoints = 30
        DX = dimensions(dgp)

        println(dgpmeta)
        fig = Figure(; size=(150 * 4, 150 * DX))
        for direction in 1:DX
            for (idxinter, intercept) in enumerate([0.25f0, 0.5f0, 0.75f0])
                ax = Axis(fig[direction, idxinter])

                x = LinRange(0.0f0, 1.0f0, npoints)
                X = fill(intercept, DX, npoints)
                X[direction, :] .= x
                y = output(rng, dgp, X)

                # Use a higher resolution for the lines.
                xlines = LinRange(0.0f0, 1.0f0, 200)
                Xlines = fill(intercept, DX, 200)
                Xlines[direction, :] .= xlines
                ymean = output_mean(dgp, Xlines)
                yvar = output_variance(dgp, Xlines)

                scatter!(ax, x, y; marker='+')
                lines!(ax, xlines, ymean)
                lines!(ax, xlines, ymean + yvar; linestyle=:dash)
                lines!(ax, xlines, ymean - yvar; linestyle=:dash)
            end
        end

        display(fig)
        println()
    end

    return nothing
end
