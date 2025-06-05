using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using Distributions
import Distributions: fit_mle
using KittyTerminalImages
using LaTeXStrings
using Optim
using PlotUtils

using RunRSLBench.Experiments

include("scripts/integrations/scipy_kde.jl")

function doit(idx=50)
    @warn "Using old DGPs for now!"
    dfdgps, gitdgps = getdgps(;
        jobid="673560",
        git="bd58121b3e3029ce5099205123193721adb130f4-dirty",
    )

    (; dgp, dgpmeta) = loaddgp(dfdgps[idx, :], gitdgps)

    datas_test = loadtestdata(dgp, dgpmeta)
    data_test = datas_test[1102]

    Δ = data_test.y_test .- data_test.y_test_pred_dgp

    fig = Figure()
    axiswidth = 450

    ax1 = Axis(fig[1, 1]; width=axiswidth, height=axiswidth)
    hist!(ax1, Δ; bins=div(length(Δ), 20), normalization=:pdf)
    # let Δ = reshape(Δ, (size(Δ)..., 1))
    #     # Reflect but only at 0 and not at any relevant upper bound.
    #     κ = kde(Δ'; reflect=true, upper=2 * maximum(Δ))
    #     let Δ = (2 * minimum(Δ)):0.01:(2 * maximum(Δ))
    #         lines!(ax1, Δ, only.(κ.(Δ)); color=:orange)
    #     end
    # end
    let vals = (2 * minimum(Δ)):0.01:(2 * maximum(Δ))
        for fam in [Normal, Laplace, TDist]
            if fam == TDist
                dist = fit_mle_t(Δ)
            else
                dist = fit_mle(fam, Δ)
            end
            lines!(ax1, vals, pdf.(dist, vals); label=string(fam))
        end
    end
    axislegend(ax1; position=:rt)
    resize_to_layout!(fig)
    display(fig)
    println()

    fig = Figure()
    axiswidth = 450
    ax2 = Axis(fig[1, 1]; width=axiswidth, height=axiswidth)
    # qqplot!(ax2, Normal, Δ; qqline=:identity)
    qqplot!(ax2, Laplace, Δ; qqline=:identity)
    resize_to_layout!(fig)
    display(fig)
    println()

    Main.@infiltrate
    error("Infiltrated")

    fig = Figure()
    axiswidth = 450
    ax1 = Axis(fig[1, 1]; width=axiswidth, height=axiswidth)
    hist!(ax1, Δ; bins=div(length(Δ), 20), normalization=:pdf)
    gmm = GMM(4, reshape(Δ, (:, 1)))
    xs = range(minimum(Δ); stop=maximum(Δ), length=500)
    lines!(ax1, xs, pdf(MixtureModel(gmm), xs))
    resize_to_layout!(fig)
    display(fig)
    println()

    fig = Figure()
    axiswidth = 450
    ax2 = Axis(fig[1, 1]; width=axiswidth, height=axiswidth)
    # qqplot!(ax2, Normal, Δ; qqline=:identity)
    qqplot!(ax2, MixtureModel(gmm), Δ; qqline=:identity)
    resize_to_layout!(fig)
    display(fig)
    println()

    return nothing
end

function fit_mle_t(data::AbstractVector{<:Real})
    # Negative log-likelihood for LocationScale(TDist)
    function nll_t(params)
        μ, logσ, logν = params
        σ = exp(logσ)
        ν = exp(logν)
        dist = LocationScale(μ, σ, TDist(ν))
        return -sum(logpdf.(dist, data))
    end

    # Initial guesses
    μ0 = mean(data)
    σ0 = std(data)
    ν0 = 5.0
    x0 = [μ0, log(σ0), log(ν0)]

    # Define lower and upper bounds (logσ and logν bounded away from -Inf)
    lower = [-Inf, log(1e-6), log(1.01)]   # ν > 1 to ensure finite mean
    upper = [Inf, log(1e6), log(1e3)]

    # Optimize
    result = Optim.optimize(nll_t, lower, upper, x0, Fminbox(BFGS()))
    p = Optim.minimizer(result)

    μ̂ = p[1]
    σ̂ = exp(p[2])
    ν̂ = exp(p[3])

    return LocationScale(μ̂, σ̂, TDist(ν̂))
end
