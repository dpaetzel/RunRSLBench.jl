using RunRSLBench.Experiments
using RunRSLBench.Plots

plus(x) = max(0, x)
softplus(x) = log(1 + exp(x))

h1(r; r0=10, p=2.0) = (plus(r - r0) / r0)^p
h2(r; r0=10, p=2.0) = (softplus(r - r0) / r0)^p
h3(r; r0=10, p=2.0, s=r0 / 3) = (softplus((r - r0) / s) / softplus(1 / s))^p

function doit()
    set_mytheme!()
    X = 1:5:101
    Xzoom = 1:10

    fig = Figure(; figure_padding=10)
    ax = Axis(
        fig[1, 1];
        width=150,
        height=150,
        xlabel="Rule Set Size",
        ylabel="Complexity Penalty",
    )
    # lines!(ax, X, h1.(X); label="h1", marker='+', linestyle=:dash)
    # lines!(ax, X, h2.(X); label="h2", marker='+', linestyle=:dash)
    lines!(ax, X, h2.(X); alpha=0.5)
    plot!(ax, X, h2.(X))
    # axislegend(ax; position=:lt)

    # ax = Axis(fig[1, 2]; width=150, height=150, yscale=log10)
    # scatterlines!(ax, Xzoom, h1.(Xzoom) .+ 1e-12; label="h1")
    # scatterlines!(ax, Xzoom, h2.(Xzoom) .+ 1e-12; label="h2")
    # # scatterlines!(ax, Xzoom, h3.(Xzoom); label="h3")
    # axislegend(ax; position=:lt)

    resize_to_layout!(fig)
    display(fig)
    println()

    CairoMakie.save(plotsdir("ComplexityPenaltyFunction.pdf"), fig)

    return nothing
end
