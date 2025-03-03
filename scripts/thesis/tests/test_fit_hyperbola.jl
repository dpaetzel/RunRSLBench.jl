using Optim
using Random

using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

"""
```
julia> a = [1, 1, 2, 10, 2]
julia> b = [0, -1, -1, -1, -1]
julia> c = [0, 0, 0, 0, 0]
julia> d = [1, 1, 1, 1, 3]
julia> f(x, a, b, c, d) = @. -a * x^(-d) + b * x + c
julia> X = collect(-1:0.02:10)
julia> ys = f.(Ref(X), a, b, c, d)
julia> for y in ys
julia>     fig = Figure()
julia>     ax = Axis(fig[1, 1]; limits=(nothing, (-10, 10)))
julia>     lines!(ax, X, y)
julia>     display(current_figure())
julia>     println()
julia> end
```
"""
function test_fit_hyperbola(rng=Random.Xoshiro(1))
    x = collect(1:99)
    y = @. -(0.1 * x)^(-1) - 0.01 * x + 10
    ynoisy = y .+ 0.3 .* randn(Random.Xoshiro(7), length(y))

    nparams = 4
    model(params, x) =
        @. params[1] * x^(-params[2]) + params[3] * x + params[4]
    ferror(params) = sum((model(params, x) .- y) .^ 2)

    fig = Figure()
    ax = Axis(fig[1, 1])
    lines!(ax, x, y; linestyle=:dash)
    scatter!(ax, x, ynoisy)
    # Check how sensitive this is wrt starting values.
    for _ in 1:10
        opt = optimize(ferror, rand(rng, nparams), Newton())
        # opt = optimize(ferror, fill(0.0, 4), Newton())
        params_opt = Optim.minimizer(opt)
        lines!(
            ax,
            x,
            model(params_opt, x);
            label="ferror=$(ferror(params_opt))",
        )
    end
    axislegend(ax; position=:rb)
    display(fig)
    println()

    # Now with restarts.
    nrestarts = 20
    minimum_best = Inf
    params_best = fill(NaN, nparams)
    for _ in 1:nrestarts
        opt = optimize(ferror, rand(rng, nparams), Newton())
        params_opt = if minimum(opt) < minimum_best
            minimum_best = minimum(opt)
            params_best = Optim.minimizer(opt)
        end
    end

    fig = Figure()
    ax = Axis(fig[1, 1])
    lines!(ax, x, y; linestyle=:dash, label="Ground truth")
    scatter!(ax, x, ynoisy; label="Noisy data")
    lines!(ax, x, model(params_best, x); label="Model")
    axislegend(ax; position=:rb)
    display(fig)
    println()

    return nothing
end
