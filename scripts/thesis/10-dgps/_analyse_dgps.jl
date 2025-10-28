using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using Distributions
import Distributions: fit_mle
using KittyTerminalImages
using LaTeXStrings
using Optim
using PlotUtils
using StatsBase

using RunRSLBench.Experiments
using RunRSLBench.Plots
using RSLModels.Models

include("../../integrations/scipy_kde.jl")

function DrWatson._wsave(filename, fig::Figure, args...; kwargs...)
    return CairoMakie.save(filename, fig)
end

thegrid = AOG.mapping(;
    col=:DX => prettyval(:DX),
    row=:rate_coverage_min => prettyval(:rate_coverage_min),
    color=:K => prettyval(:K) => "",
    marker=:K => prettyval(:K) => "",
)
# This could be made nicer/less hardcoded/less repetitive but no time rn.
categoriesK = prettyval(:K).([1, 2, 4, 9, 20])
thescales = AOG.scales(;
    Marker=(; categories=categoriesK),
    Color=(; categories=categoriesK, palette=AOG.from_continuous(:viridis)),
)

"""
SE at each quantile.
"""
function pointwise_se(N::Int, probs, dist::UnivariateDistribution)
    qs = quantile.(Ref(dist), probs)
    pdfs = pdf.(Ref(dist), qs)
    return 1.0 ./ (sqrt(N) .* pdfs)
end

function doit(; small)
    set_mytheme!()

    # @warn "Using old DGPs for now!"
    # dfdgps, gitdgps = getdgps(;
    #     jobid="673560",
    #     git="bd58121b3e3029ce5099205123193721adb130f4-dirty",
    # )
    dfdgps, gitdgps = getdgps()

    let dfdgps = @subset dfdgps :K .> 1
        fig = AOG.draw(
            AOG.data(dfdgps) *
            thegrid *
            AOG.mapping(
                :rate_overlap => pretty(:rate_overlap),
                :rate_coverage => pretty(:rate_coverage),
            ) *
            AOG.visual(Scatter),
            thescales;
            facet=(; linkyaxes=:minimal),
            axis=(;
                width=100,
                height=100,
                xticks=WilkinsonTicks(2; k_max=3),
                yticks=WilkinsonTicks(2; k_max=3),
            ),
        )

        # Hack away the K=1. It's included as a category to “reserve” a color
        # for it (so that colors are synced with other plots that do include
        # K=1).
        leg = content(fig.figure[:, end])
        leg.entrygroups[][1] =
            (leg.entrygroups[][1][1], leg.entrygroups[][1][2][2:(end - 1)])
        notify(leg.entrygroups)

        display(fig)
        println()

        fpath_save = plotsdir(
            "analyse_dgps",
            savename("RateOverlapRateCoverage", (; small), "pdf"),
        )
        safesave(fpath_save, fig)
    end

    # This may take a few minutes.
    nmatchingpatterns(; small)

    for rcm in [0.5, 0.8]
        errordistqq(rcm; small)
        check_excess_kurtosis(rcm; small)
    end

    return nothing
end

function nmatchingpatterns(; small)
    @warn "This is all with datas[102], i.e. a single dataset per DGP"
    dfdgps, gitdgps = getdgps()

    function npatterns(row)
        (; dgp, dgpmeta) = loaddgp(row, gitdgps)
        datas = loadtrainingdata(dgpmeta; small)
        data = datas[102]
        X = Matrix(data.X)'
        M = Models.match(dgp, X)
        cm = countmap(eachrow(M))
        return length(cm)
    end

    dfdgps[!, :npatterns] = npatterns.(eachrow(dfdgps))

    let dfdgps = @subset dfdgps :K .> 1
        fig = AOG.draw(
            AOG.data(dfdgps) *
            thegrid *
            AOG.mapping(
                :rate_overlap => pretty(:rate_overlap),
                :npatterns => "Number of Unique Matching Patterns",
            ) *
            AOG.visual(Scatter),
            thescales;
            axis=(;
                yscale=log10,
                width=100,
                height=100,
                xticks=WilkinsonTicks(2; k_max=3),
                yticks=(
                    [10^0, 10^1, 10^2, 10^3],
                    [L"10^0", L"10^1", L"10^2", L"10^3"],
                ),
                limits=(nothing, (1, nothing)),
            ),
        )

        # Hack away the K=1. It's included as a category to “reserve” a color
        # for it (so that colors are synced with other plots that do include
        # K=1).
        leg = content(fig.figure[:, end])
        leg.entrygroups[][1] =
            (leg.entrygroups[][1][1], leg.entrygroups[][1][2][2:(end - 1)])
        notify(leg.entrygroups)

        display(fig)
        println()

        fpath_save = plotsdir(
            "analyse_dgps",
            savename("RateOverlapNPatterns", (; small), "pdf"),
        )
        safesave(fpath_save, fig)
    end

    return nothing
end

function errordistqq(rcm; dist=Normal(), small)
    dfdgps, gitdgps = getdgps()

    # Extract the distribution type name without the eltype.
    #
    # Gotta apply `String` in the end because `Base.match` gives me a
    # `SubString` and that is ignored by `savename`.
    strdist = String(Base.match(r"^([^{]*).*", string(dist))[1])

    DXs = sort(unique(dfdgps.DX))
    Ks = sort(unique(dfdgps.K))

    fig = Figure()
    ncols = length(DXs)
    maxpoints = 1000

    let dfdgps = @subset dfdgps :rate_coverage_min .== rcm
        for (idxDX, DX) in enumerate(DXs)
            for (idxK, K) in enumerate(Ks)
                lengths = []
                let dfdgps = @subset dfdgps :DX .== DX .&& :K .== K
                    ax = Axis(
                        fig[idxK, idxDX];
                        width=150,
                        height=150,
                        # Just for checking whether labels are right.
                        # title="DX=$DX, K=$K",
                    )
                    hidedecorations!(ax; ticks=false)

                    # Add 95% HDI band for reference. We want to draw the band
                    # first so that it is drawn behind the lines added later.
                    #
                    # Get the length of the training dataset of the first DGP in
                    # the current group (the dataset sizes of the DGPs in the
                    # group are equal; this is sanity checked later to be sure).
                    n = length(
                        first(
                            values(
                                loadtrainingdata(
                                    loaddgp(dfdgps[1, :], gitdgps).dgpmeta;
                                    small,
                                ),
                            ),
                        ).y,
                    )
                    maxpoints = 1000
                    # Since all have the same length, we can compute subsampling
                    # indices once.
                    (idx, probs) = subsample(n; maxpoints)
                    qtheo = quantile.(Ref(dist), probs)

                    # Since `dist` is symmetric, don't need to also use
                    # `quantile(dist, 0.025)`.
                    z₉₅ = quantile(dist, 0.975)
                    pdfq = pdf.(Ref(dist), qtheo)
                    se = @. sqrt(probs * (1 - probs) / n) / pdfq
                    # 95 % half-width.
                    half = z₉₅ .* se
                    # Since worm plot, centered on 0 (for QQ plot, center this
                    # on the diagonal).
                    lower, upper = -half, half
                    lines!(ax, qtheo, lower; color=:black)
                    lines!(ax, qtheo, upper; color=:black)
                    band!(ax, qtheo, lower, upper; color=:grey)

                    colors = Makie.wong_colors()
                    for (idxrow, row) in enumerate(eachrow(dfdgps))
                        (; dgp, dgpmeta) = loaddgp(row, gitdgps)
                        datas = loadtrainingdata(dgpmeta; small)
                        for (key, data_test) in datas
                            Δ = data_test.y .- data_test.y_pred_dgp

                            # Note length for later.
                            push!(lengths, length(Δ))

                            # Standardize and sort.
                            if dist isa Normal
                                # Transform the data to be as close to a
                                # standard normal as possible using MLE.
                                Δ = (Δ .- mean(Δ)) ./ std(Δ)
                            elseif dist isa Laplace
                                @warn "Not sure whether Laplace QQ plot as is " *
                                      "really makes sense"
                                # Transform the data to be as close to a
                                # standard Laplace as possible using MLE.
                                # https://www.wikiwand.com/en/articles/Laplace_distribution#Statistical_inference
                                Δ = (Δ .- median(Δ))
                                # Median is now zero, therefore mean absolute
                                # deviation is just the mean of the absolute
                                # values.
                                Δ = Δ ./ mean(abs.(Δ))
                            else
                                error("unsupported distribution $dist")
                            end
                            sort!(Δ)

                            # If you do use QQ plots you have to adjust the band
                            # plotted above to be centered on the diagonal
                            # instead of 0.
                            # myqqplot!(
                            mywormplot!(
                                ax,
                                Δ;
                                maxpoints,
                                dist,
                                color=colors[idxrow],
                            )
                        end
                    end

                    # Add a reference line.
                    #
                    # QQ plot reference line.
                    # ablines!(ax, [0], [1]; linestyle=:dash, color=:black)
                    # Worm plot reference line.
                    ablines!(ax, [0], [0]; linestyle=:dash, color=:black)

                    # Sanity check.
                    @assert all(lengths .== lengths[1])
                end
            end
            Label(fig[0, idxDX], prettyval(:DX)(DX); tellwidth=false)
        end
    end
    for (idxK, K) in enumerate(Ks)
        # linkyaxes!(filter(c -> typeof(c) == Axis, contents(fig[idxK, :]))...)
        Label(
            fig[idxK, length(DXs) + 1],
            prettyval(:K)(K);
            tellheight=false,
            rotation=-pi / 2,
            padding=(-15, 0, 0, 0),
        )
    end
    linkyaxes!(filter(c -> typeof(c) == Axis, contents(fig[:, :]))...)
    linkxaxes!(filter(c -> typeof(c) == Axis, contents(fig[:, :]))...)

    for ax in contents(fig[end, :])
        if typeof(ax) == Axis
            ax.xticklabelsvisible = true
        end
    end

    for ax in contents(fig[:, begin])
        if typeof(ax) == Axis
            ax.yticklabelsvisible = true
        end
    end

    Label(
        fig[:, begin - 1],
        # L"\textbf{Deviation from %$(string(dist))} / $\sqrt{N}$";
        "Deviation of DGP Error Quantiles from Normal";
        rotation=pi / 2,
        tellheight=false,
        padding=(0, -15, 0, 0),
        font=:bold,
    )

    Label(
        fig[end + 1, :],
        "$strdist Quantile";
        tellwidth=false,
        padding=(0, 0, 0, -15),
        font=:bold,
    )

    resize_to_layout!(fig)
    display(fig)
    println()

    fpath_save = plotsdir(
        "analyse_dgps",
        savename("QQPlotDGPError", (; rcm, dist=strdist, small), "pdf"),
    )
    safesave(fpath_save, fig)

    return nothing
end

"""
Generate an index to subsample a vector of length `n` using equidistant
quantiles.
"""
function subsample(n; maxpoints=1000)
    # Instead of choosing indices equally spaced in data space and then
    # probabilities based on those, let's choose probabilities first to not have
    # a much higher density of probability values in the center.
    #
    # Old (equidistant in data space):
    #
    # Since only `maxpoints` points will be plotted, decide which indices to
    # keep.
    # idx =
    #     n ≤ maxpoints ? eachindex(Δ) :
    #     round.(Int, range(1, n; length=maxpoints))
    #
    # Standard way to compute probabilities for the kept order statistics (-0.5
    # to center each bin and avoid 0 and 1).
    # probs = (@. (idx - 0.5) / n)
    #
    # New (equidistant probabilities):

    if n ≤ maxpoints
        idx = 1:n
        probs = (@. (idx - 0.5) / n)
    else
        # `maxpoints` many equidistant target probabilities (excluding 0 and 1,
        # centred like `(idx - 0.5)/n`).
        probs = LinRange(0.5 / maxpoints, 1 - 0.5 / maxpoints, maxpoints)

        # Convert probabilities to ranks. The lowest `probs .* n` is still >0.5
        # because n > maxpoints in this `else` branch. Therefore `round` is the
        # correct thing to do to get valid indices.  Also, remove duplicates
        # (note that this may result in slightly less than `maxpoints` points in
        # the end).
        idx = unique(round.(Int, probs .* n))
    end
    return (idx, probs)
end

function myqqplot!(ax, Δ; maxpoints=1000, dist, kwargs...)
    if !issorted(Δ)
        error("data Δ has to be sorted")
    end

    (idx, probs) = subsample(length(Δ); maxpoints)

    # Compute theoretical quantiles.
    qtheo = quantile.(Ref(dist), probs)

    # This estimate is off. Let's not overcomplicate things too much.
    #
    # Standard errors at each probability.
    # se = sqrt.(probs .* (1 .- probs) ./ n) ./ pdf.(Ref(dist), qtheo)
    #
    # What to actually plot (“detrended residuals”).
    # y = (Δ[idx] .- qtheo) ./ se

    # While I would love to do worm plots, they are more difficult to explain
    # and it probably doesn't matter much anyways.
    # What to actually plot (“detrended residuals”).
    # y = Δ[idx] .- qtheo
    # lines!(ax, qtheo, y; kwargs...)

    lines!(ax, qtheo, Δ[idx]; kwargs...)

    return ax
end

function mywormplot!(ax, Δ; maxpoints=1000, dist, kwargs...)
    if !issorted(Δ)
        error("data Δ has to be sorted")
    end

    (idx, probs) = subsample(length(Δ); maxpoints)

    # Compute theoretical quantiles.
    qtheo = quantile.(Ref(dist), probs)

    # This estimate is off. Let's not overcomplicate things too much.
    #
    # Standard errors at each probability.
    # se = sqrt.(probs .* (1 .- probs) ./ n) ./ pdf.(Ref(dist), qtheo)
    #
    # What to actually plot (“detrended residuals”).
    # y = (Δ[idx] .- qtheo) ./ se

    # While I would love to do worm plots, they are more difficult to explain
    # and it probably doesn't matter much anyways.
    # What to actually plot (“detrended residuals”).
    # y = Δ[idx] .- qtheo
    # lines!(ax, qtheo, y; kwargs...)

    lines!(ax, qtheo, Δ[idx] - qtheo; kwargs...)

    return ax
end

# DGP error analysis.
#
# I've visually inspected a handful and confirmed for myself that DGP error
# is not normal and likely multimodal.
function checkerrordistmanyaxes(; small)
    # @warn "Using old DGPs for now!"
    # dfdgps, gitdgps = getdgps(;
    #     jobid="673560",
    #     git="bd58121b3e3029ce5099205123193721adb130f4-dirty",
    # )
    dfdgps, gitdgps = getdgps()

    errquantiles = []
    max_pts = 1000
    probs = LinRange(0, 1, max_pts + 2)[(begin + 1):(end - 1)]

    fig = Figure()
    ncols = 5
    for (i, row) in enumerate(eachrow(dfdgps)[begin:50])
        figrow = div(i - 1, ncols) + 1
        figcol = mod(i - 1, ncols) + 1
        ax = Axis(fig[figrow, figcol]; height=100, width=100)

        (; dgp, dgpmeta) = loaddgp(row, gitdgps)
        datas = loadtrainingdata(dgpmeta; small)
        data_test = datas[1102]
        Δ = data_test.y .- data_test.y_pred_dgp

        # Standardize.
        Δ = (Δ .- mean(Δ)) ./ std(Δ)

        qΔ = quantile(Δ, probs)
        qnormal = quantile.(fit_mle(Normal, Δ), probs)

        # scatter!(ax, qnormal, qΔ)
        lines!(ax, qnormal, qΔ)

        # Add a reference line. Since we standardize the data, we can simply
        # draw a 45° diagonal.
        minref, maxref = extrema(qnormal)
        lines!(
            ax,
            [minref, maxref],
            [minref, maxref];
            linestyle=:dash,
            color=:black,
        )
    end

    resize_to_layout!(fig)
    display(fig)
    println()

    Main.@infiltrate
    error("Infiltrated")

    return nothing
end

function snippetserrordist()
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

function check_excess_kurtosis(rcm; small)
    set_mytheme!()

    dfdgps, gitdgps = getdgps(;)

    kurts = []
    for (idxrow, row) in enumerate(eachrow(dfdgps))
        (; dgp, dgpmeta) = loaddgp(row, gitdgps)
        datas = loadtrainingdata(dgpmeta; small)

        # Note that `kurtosis` by default returns excess kurtosis.
        push!(
            kurts,
            median(
                kurtosis(
                    reduce(
                        vcat,
                        [data.y .- data.y_pred_dgp for data in values(datas)],
                    ),
                ),
            ),
            # kurtosis(datas[100].y .- datas[100].y_pred_dgp),
        )
    end
    dfdgps[!, :kurtosis] = kurts
    fig = Figure()
    # xticks =
    #     round(Int, minimum(dfdgps.kurtosis)):round(
    #         Int,
    #         maximum(dfdgps.kurtosis),
    #     )
    # ax = Axis(fig[1, 1]; xticks)
    ax = Axis(fig[1, 1])
    hist!(ax, dfdgps.kurtosis; bins=20)
    display(fig)
    println()

    # Add empirical kurtosis of samples from normal at these sample sizes.
    nk = Dict(
        DX => normkurtosis(Models.Ns_precomputed_small[DX]) for
        DX in unique(dfdgps.DX)
    )
    @rtransform! dfdgps :N = Models.Ns_precomputed_small[:DX]
    @rtransform! dfdgps :normkurtosisl = nk[:DX][1]
    @rtransform! dfdgps :normkurtosisu = nk[:DX][2]

    let dfdgps = @chain dfdgps begin
            @rsubset :rate_coverage_min == rcm
            @orderby :kurtosis
            # Add indices per group for plotting.
            @groupby [:DX, :K]
            @transform :idx = 1:5
        end
        fig = AOG.draw(
            AOG.data(dfdgps) *
            AOG.mapping(; col=:DX => prettyval(:DX), row=:K => prettyval(:K)) *
            # AOG.mapping(:sha => AOG.nonnumeric, :kurtosis) *
            (
                AOG.mapping(:normkurtosisl, :normkurtosisu) * AOG.visual(
                    HSpan;
                    alpha=0.2,
                    color=:grey,
                    # strokecolor=:grey,
                    # linestyle=:dash,
                    # overdraw=false,
                ) +
                AOG.mapping(
                    :idx => AOG.nonnumeric => "DGP",
                    :kurtosis => "Median Kurtosis of DGP Error on 3 Datasets";
                    color=:kurtosis => <(0) => "Kurtosis is positive?",
                ) * AOG.visual(BarPlot; overdraw=true)
            );
            facet=(; linkxaxes=:none, linkyaxes=:minimal),
            legend=(; show=false),
            axis=(;
                ylabel="Median Kurtosis of DGP Error on 3 Datasets",
                xticklabelsvisible=false,
                xticksvisible=false,
                ygridvisible=true,
            ),
        )
        display(fig)
        println()

        fpath_save = plotsdir(
            "analyse_dgps",
            savename("Kurtosis", (; rcm, small), "pdf"),
        )
        safesave(fpath_save, fig)
    end

    @show count(>(1), dfdgps.kurtosis)
    @show count(<(0), dfdgps.kurtosis)

    return nothing
end

function normkurtosis(N)
    kurts = [kurtosis(randn(N)) for _ in 1:100000]
    return quantile.(Ref(kurts), [0.005, 0.995])
end
