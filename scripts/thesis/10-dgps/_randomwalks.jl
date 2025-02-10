using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using DrWatson
using KittyTerminalImages
using LaTeXStrings
using ProgressMeter
using Serialization

using Accessors
using DataFrames
using DataFramesMeta
using Distributions
using MLJ
using Random
using StatsBase

using RSLModels.Intervals
using RSLModels.Models
using RSLModels.ScoresLiterate
using RSLModels.Utils

using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.SklearnDT
using RunRSLBench.SupRB

using MGARegressors
const MGA = MGARegressors

# TODO Deduplicate with compare_draw_summaries.jl
function DrWatson._wsave(filename, df::DataFrame, args...; kwargs...)
    return serialize(filename, df)
end

function getdgp(rngmodel, DX; rate_coverage_min=0.8f0)
    @warn "getdgp is deprecated, I use the DGP set from Experiments.dgp now"
    condset0 = getcondset(rngmodel, DX, rate_coverage_min)
    while length(condset0) != 2
        condset0 = getcondset(rngmodel, DX, rate_coverage_min)
    end
    return dgp = draw_model(rngmodel, condset0)
end

# TODO Deduplicate with compare_draw_summaries.jl
function getcondset(rng, DX, rate_coverage_min)
    # TODO I changed the `mean_beta` distribution here!
    mean_beta = Float32(rand(rng, Uniform(0.1f0, 0.9f0)))
    rate_var_beta = Float32(rand(rng, Uniform(0.0f0, 1.0f0)))
    spread_min = Float32(rand(rng, Uniform(0.0f0, 0.5f0)))

    vardist = varfromrate(mean_beta, rate_var_beta)
    dist = fit_moments(Beta, mean_beta, vardist)

    rate_coverage, intervals = draw_intervals(
        rng,
        DX;
        rate_coverage_min=rate_coverage_min,
        params_spread=(; a=dist.α, b=dist.β),
        spread_min=spread_min,
        usemmap=false,
        n_intervals_max=10,
    )
    return intervals
end

function getcond(rng, X)
    # TODO I changed the `mean_beta` distribution here!
    mean_beta = Float32(rand(rng, Uniform(0.1f0, 0.9f0)))
    rate_var_beta = Float32(rand(rng, Uniform(0.0f0, 1.0f0)))
    spread_min = Float32(rand(rng, Uniform(0.0f0, 0.5f0)))

    vardist = varfromrate(mean_beta, rate_var_beta)
    dist = fit_moments(Beta, mean_beta, vardist)

    # Select a point to cover.
    idx = rand(rng, axes(X, 2))
    x = X[:, idx]

    interval = draw_interval(
        rng,
        x;
        params_spread=(; a=dist.α, b=dist.β),
        spread_min=spread_min,
    )

    # Retry until at least 2 data points are matched. This is ugly and expensive
    # but ok for the purposes of this simulation.
    M = elemof(X, interval)
    while any(count.(eachcol(M)) .< 2)
        interval = draw_interval(
            rng,
            x;
            params_spread=(; a=dist.α, b=dist.β),
            spread_min=spread_min,
        )
        M = elemof(X, interval)
    end

    return interval
end

function onestep(rng, condset, X; rate_std, p_rmadd, xmin, xmax)
    condsetnext = MGA.mutate_all_bounds(rng, condset, rate_std, xmin, xmax)

    # While there are conditions that match less than 2 data points, retry
    # bound mutation. This is ugly and expensive but for the purposes of this
    # simulation I don't care.
    M = elemof(X, condsetnext)
    while any(count.(eachcol(M)) .< 2)
        condsetnext = MGA.mutate_all_bounds(rng, condset, rate_std, xmin, xmax)
        M = elemof(X, condsetnext)
    end

    if length(condsetnext) > 1 && rand(rng) < p_rmadd
        idx = rand(rng, eachindex(condsetnext))
        deleteat!(condsetnext, idx)
    end

    if rand(rng) < p_rmadd
        cond = getcond(rng, X)
        push!(condsetnext, cond)
    end

    return condsetnext
end

function walk(
    seed,
    dgp,
    datagen;
    nsteps=50,
    rate_std=0.05f0,
    p_rmadd=0.1f0,
    worse_factor=1,
    visualize=false,
    factor_Ntest=20,
)
    condset0 = dgp.conditions
    condset0_ndef = filter(c -> !c.isdefault, condset0)
    K = length(condset0_ndef)
    N = datagen.Nfactor * 2^dimensions(dgp)

    rngdata = Random.Xoshiro(seed + 1)
    rngwalk = Random.Xoshiro(seed + 2)

    # Generate data.
    if datagen.type == :uniform
        X, y, _ = draw_data(rngdata, dgp, N)
        X_test, y_test, _ = draw_data(rngdata, dgp, factor_Ntest * N)
    elseif datagen.type == :perrule
        X, y, _ = draw_data_perrule(
            rngdata,
            dgp,
            N;
            defrulequota=datagen.defrulequota,
        )
        X_test, y_test, _ = draw_data_perrule(
            rngdata,
            dgp,
            factor_Ntest * N;
            defrulequota=datagen.defrulequota,
        )
    end

    # Prepare performance measurements.
    ypred_test = output_mean(dgp, X_test)
    # p(error not worse than worse_factor DGP error)
    function p_nwdgpe(ypred_test_)
        return count(
            abs.(y_test .- ypred_test_) .<=
            worse_factor .* abs.(y_test .- ypred_test),
        ) / length(ypred_test)
    end

    # Fitness function configuration.
    max_genome_length = 40
    negaicc = MGA.mkffunc(MGA.NegAICFitness(X_test, y_test))

    # Perform a refit of the initial model to gauge the influence of the
    # refitting on the metrics.
    dgp_refit, _ = fitmodel(condset0_ndef, X, y)
    refits = (;
        Ks=K,
        dissims=ScoresLiterate.dissim(condset0, dgp_refit.conditions, X),
        ps_nwdgpe=p_nwdgpe(output_mean(dgp_refit, X_test)),
        suprbfitnesss=suprbfitness(
            dgp_refit,
            X_test,
            y_test,
            max_genome_length,
        ),
        negaiccs=negaicc(dgp_refit),
    )

    # Setup logging.
    condsets_ndef::Vector{Vector{Intervals.Interval{Float32}}} =
        [deepcopy(condset0)]
    steps::Vector{Int} = [0]
    Ks::Vector{Int} = [length(condset0_ndef)]
    dissims::Vector{Float32} = [0.0f0]
    ps_nwdgpe::Vector{Float32} = [p_nwdgpe(ypred_test)]
    suprbfitnesss::Vector{Float32} =
        [suprbfitness(dgp, X_test, y_test, max_genome_length)]
    negaiccs::Vector{Float32} = [negaicc(dgp)]

    condsetcurr_ndef = deepcopy(condset0_ndef)
    for step in 1:nsteps
        # Make a step.
        condsetcurr_ndef = onestep(
            rngwalk,
            condsetcurr_ndef,
            X;
            (; rate_std, p_rmadd)...,
            xmin=dgp.x_min,
            xmax=dgp.x_max,
        )

        modelcurr, _ = fitmodel(condsetcurr_ndef, X, y)
        condsetcurr = modelcurr.conditions

        # Log step.
        push!(condsets_ndef, condsetcurr_ndef)
        push!(steps, step)
        push!(Ks, length(condsetcurr_ndef))
        push!(dissims, ScoresLiterate.dissim(condset0, condsetcurr, X);)
        push!(ps_nwdgpe, p_nwdgpe(output_mean(modelcurr, X_test)))
        push!(
            suprbfitnesss,
            suprbfitness(modelcurr, X_test, y_test, max_genome_length),
        )
        push!(negaiccs, negaicc(modelcurr))
    end # for step

    if visualize
        nplot = 16
        fig = Figure(; size=(600, 450))
        grididxs = gridindices(nplot; ncolumns=4)
        for (idx, grididx) in enumerate(grididxs)
            ax = Axis(
                fig[grididx...];
                title=L"d_X(\Psi^{(1)}, \Psi^{(2)}) = %$(dissims[idx])",
                xticks=[0, 1],
                yticks=[0, 1],
            )
            scatter!(
                ax,
                X[1, :],
                X[2, :];
                marker='+',
                colormap=:greys,
                color=y,
            )
            for cond in condsets_ndef[idx]
                poly!(ax, cond; args_poly_condset...)
            end
        end
        display(fig)
        println()
    end

    return (; steps, Ks, dissims, ps_nwdgpe, suprbfitnesss, negaiccs), refits
end

function plotone(;
    conf,
    steps,
    Ks,
    dissims,
    ps_nwdgpe,
    suprbfitnesss,
    negaiccs,
)
    @warn "refits is ain't used in `plotone` yet"
    nplot = length(Ks)
    fig = Figure()
    ax = Axis(fig[1, 1]; title="K")
    lines!(ax, steps[1:nplot], Ks[1:nplot]; label="K")
    ax = Axis(fig[1, 2]; title=L"d_X(\Psi^{(1)}, \Psi^{(2)})")
    lines!(
        ax,
        steps[1:nplot],
        dissims[1:nplot];
        label=L"d_X(\Psi^{(1)}, \Psi^{(2)})",
    )
    ax = Axis(fig[1, 3]; title="p(AE ≯ $(conf.worse_factor) DGPAE)")
    lines!(
        ax,
        steps[1:nplot],
        ps_nwdgpe[1:nplot];
        label="p(AE ≯ $(conf.worse_factor) DGPAE)",
    )
    ax = Axis(fig[2, 1]; title="SupRB fitness")
    lines!(ax, steps[1:nplot], suprbfitnesss[1:nplot]; label="SupRB fitness")
    # ax = Axis(fig[2, 2]; title="max(NegAICc/N, -100)")
    # # idx_nsmall = findall(.>(-100), negaiccs)
    # # idx_small = findall(.<=(-100), negaiccs)
    # negaiccs_clamp = max.(negaiccs[1:nplot] ./ N, -100)
    # scatter!(
    #     ax,
    #     steps[1:nplot],
    #     negaiccs_clamp;
    #     label="max(NegAICc/N, -100)",
    #     marker=ifelse.(negaiccs_clamp .> -100, '+', '.'),
    #     color=ifelse.(
    #         negaiccs_clamp .> -100,
    #         Makie.wong_colors()[1],
    #         Makie.wong_colors()[2],
    #     ),
    # )
    return display(fig)
end

"""
Summary can be one of `:median` or `:mean`. Note that if you have `iqr=true`
then `:median` makes more sense.
"""
function plot_nwalks_1dgp!(
    ax,
    conf,
    df,
    field=:Ks;
    summary=:median,
    all=true,
    iqr=false,
    dfrefits=nothing,
)
    if all
        # Plot the individual walks as well.
        #
        # Note that there exists `series` in Makie but that is dumb to use (have to
        # transform the data to use it).
        for idwalk in unique(df.idwalk)
            df_ = @subset df :idwalk .== idwalk
            scatterlines!(
                ax,
                df_.steps,
                df_[:, field];
                # TODO Fix alpha not being respected
                alpha=0.1,
                color=:grey,
                marker='+',
                linewidth=0.5,
            )
        end
    end

    dfstats = @by df :steps begin
        :mean = mean($field)
        :median = median($field)
        :perc25 = quantile($field, 0.25)
        :perc75 = quantile($field, 0.75)
    end
    scatterlines!(
        ax,
        dfstats.steps,
        dfstats[:, summary];
        marker='+',
        linewidth=2,
    )

    if iqr
        band!(ax, dfstats.steps, dfstats.perc25, dfstats.perc75; alpha=0.3)
    end

    if !isnothing(dfrefits)
        scatter!(ax, fill(0, nrow(dfrefits)), dfrefits[:, field])
    end

    return ax
end

function plot_nwalks_ndgps!(ax, conf, df, field=:Ks)
    @chain df begin
        @orderby :iddgp
        @groupby [:iddgp]
        combine(_) do sdf
            return plot_nwalks_1dgp!(
                ax,
                conf,
                sdf,
                field;
                all=false,
                iqr=true,
                summary=:median,
            )
        end
    end
    return ax
end

function doitonce()
    DX = 2

    rate_coverage_min = 0.8f0

    df = DataFrame()

    git = "1916e90dde807ffaf70291923f618ffca697c994-dirty"
    jobid = "657231"
    dfdgps, _ = Experiments.dgps(jobid; git=git)

    # Filter 2D DGPs with rcm=0.8.
    dfdgps = @subset dfdgps $"DX" .== 2 .&&
                   $"rate_coverage_min" .== 0.8f0 .&&
                   $"K" .== 2
    dfdgp = @subset dfdgps $"rate_overlap" .== median($"rate_overlap")
    if nrow(dfdgp) != 1
        error("median not unambiguous")
    end
    dgp = only(dfdgp.dgp)

    seed = 1
    Nfactor = 50
    conf = (;
        nsteps=50,
        rate_std=0.05f0,
        p_rmadd=0.1f0,
        worse_factor=1,
        factor_Ntest=20,
    )
    datagen = (; type=:uniform, Nfactor=50)
    logs, refits = walk(seed, dgp, datagen; conf..., visualize=true)

    plotone(; conf, logs...)

    return nothing
end

function doonemanytimes(nwalks, N; DX=2, rate_coverage_min=0.8f0)
    df = DataFrame()

    git = "1916e90dde807ffaf70291923f618ffca697c994-dirty"
    jobid = "657231"
    dfdgps, _ = Experiments.dgps(jobid; git=git)

    # Filter 2D DGPs with rcm=0.8.
    dfdgps = @subset dfdgps $"DX" .== DX .&&
                   $"rate_coverage_min" .== rate_coverage_min .&&
                   $"K" .== 2
    dfdgp = @subset dfdgps $"rate_overlap" .== median($"rate_overlap")
    if nrow(dfdgp) != 1
        error("median not unambiguous")
    end
    dgp = only(dfdgp.dgp)

    conf = (;
        nsteps=49,
        rate_std=0.05f0,
        p_rmadd=0.1f0,
        worse_factor=1.01,
        factor_Ntest=20,
    )

    dflogs = DataFrame()
    dfrefits = DataFrame()
    for idwalk in 1:nwalks
        logs, refits = walk(idwalk, dgp, N; conf...)
        dflogs_ = DataFrame(logs)
        dflogs_[!, :idwalk] = fill(idwalk, nrow(dflogs_))
        append!(dflogs, dflogs_; cols=:union)
        append!(dfrefits, pairs(refits); cols=:union)
    end

    fig = Figure()
    ax = Axis(fig[1, 1]; title="K")
    plot_nwalks_1dgp!(ax, conf, dflogs, :Ks; dfrefits=dfrefits)

    ax = Axis(fig[1, 2]; title=L"d_X(\Psi^{(1)}, \Psi^{(2)})")
    plot_nwalks_1dgp!(ax, conf, dflogs, :dissims; dfrefits=dfrefits)

    ax = Axis(fig[1, 3]; title="p(AE ≯ $(conf.worse_factor) DGPAE)")
    plot_nwalks_1dgp!(ax, conf, dflogs, :ps_nwdgpe; dfrefits=dfrefits)

    ax = Axis(fig[2, 1]; title="SupRB fitness")
    plot_nwalks_1dgp!(ax, conf, dflogs, :suprbfitnesss; dfrefits=dfrefits)

    ax = Axis(fig[2, 2]; title="max(NegAICc/N, -200)")
    dflogs[!, :negaiccs_clamp] = max.(dflogs.negaiccs ./ N, -200)
    plot_nwalks_1dgp!(ax, conf, dflogs, :negaiccs_clamp)

    display(fig)
    println()

    return nothing
end

function doseveralmanytimes(;
    nwalks,
    Nfactor,
    K=2,
    DX=2,
    rate_coverage_min=0.8f0,
    rate_std=0.1f0,
    reload=false,
)
    git = "1916e90dde807ffaf70291923f618ffca697c994-dirty"
    jobid = "657231"
    dfdgps, _ = Experiments.dgps(jobid; git=git)

    # Add a shorter DGP ID and ensure it's unique.
    @transform! dfdgps :id = first.(:sha, 6)
    @assert length(unique(dfdgps.id)) == nrow(dfdgps)

    # Filter 2D DGPs with rcm=0.8.
    dfdgps = @subset dfdgps $"DX" .== DX .&&
                   $"rate_coverage_min" .== rate_coverage_min .&&
                   $"K" .== K

    conf = (;
        nsteps=49,
        p_rmadd=0.1f0,
        worse_factor=1.1,
        rate_std,
        factor_Ntest=10,
    )

    datagens = [
        (; Nfactor, type=:uniform),
        (; Nfactor, type=:perrule, defrulequota=0.66),
        (; Nfactor, type=:perrule, defrulequota=0.33),
        (; Nfactor, type=:perrule, defrulequota=nothing),
    ]
    h4sh = hash((nwalks, K, DX, rate_coverage_min, git, jobid, conf, datagens))

    fpath = datadir(
        "10-dgps",
        "_randomwalks",
        savename("dflog", (; hash=h4sh), "jls"),
    )
    dflog = if !reload && isfile(fpath)
        @info "Deserializing existing DataFrame …"
        deserialize(fpath)
    else
        if reload
            @info "Reload requested, performing random walks …"
        else
            @info "Serialized DataFrame not found, performing random walks …"
        end
        dflog = DataFrame()
        @showprogress for datagen in datagens
            for row in eachrow(dfdgps)
                for idwalk in 1:nwalks
                    logs, refits = walk(idwalk, row.dgp, datagen; conf...)
                    dflogs_ = DataFrame(logs)
                    dflogs_[!, :idwalk] = fill(idwalk, nrow(dflogs_))
                    dflogs_[!, :iddgp] = fill(row.id, nrow(dflogs_))
                    for (key, value) in pairs(datagen)
                        dflogs_[!, key] = fill(value, nrow(dflogs_))
                    end
                    append!(dflog, dflogs_; cols=:union)
                end
            end
        end
        safesave(fpath, dflog)
        dflog
    end

    fig = Figure(; size=(1920, 1080))
    axs = Dict()
    for (col, datagen) in enumerate(datagens)
        # Filter `dflog` for the current `datagen` config (this is equivalent to
        # doing `@subset` for each field in `datagen`).
        dflog_ = innerjoin(
            dflog,
            DataFrame(pairs(datagen));
            on=collect(keys(datagen)),
            matchmissing=:equal,
        )

        # `tellwidth=false` is important as otherwise the plot widths are
        # adjusted to the text widths.
        Label(fig[1, col], string(datagen); tellwidth=false, rotation=pi / 10)

        ax = Axis(fig[2, col])#; title="K")
        plot_nwalks_ndgps!(ax, conf, dflog_, :Ks)
        push!(get!(axs, :Ks, []), ax)

        ax = Axis(fig[3, col])#; title=L"d_X(\Psi^{(1)}, \Psi^{(2)})")
        plot_nwalks_ndgps!(ax, conf, dflog_, :dissims)
        push!(get!(axs, :dissims, []), ax)

        ax = Axis(fig[4, col])
        #title=L"p(\text{AE ≯ %$(conf.worse_factor) DGPAE})",)
        plot_nwalks_ndgps!(ax, conf, dflog_, :ps_nwdgpe)
        push!(get!(axs, :ps_nwdgpe, []), ax)

        ax = Axis(fig[5, col])#; title="SupRB fitness")
        plot_nwalks_ndgps!(ax, conf, dflog_, :suprbfitnesss)
        push!(get!(axs, :suprbfitness, []), ax)

        ax = Axis(fig[6, col])#; title="NegAICc/N")
        dflog_[!, :negaiccs_over_N] =
            dflog_.negaiccs ./ (datagen.Nfactor .* 2^DX)
        plot_nwalks_ndgps!(ax, conf, dflog_, :negaiccs_over_N)
        push!(get!(axs, :negaiccs_over_N, []), ax)
    end

    for v in values(axs)
        linkyaxes!(v...)
    end

    for (row, datagen) in enumerate([
        "K",
        L"d_X(\Psi^{(1)}, \Psi^{(2)})",
        L"p(\text{AE ≯ %$(conf.worse_factor) DGPAE})",
        "SupRB fitness",
        "NegAICc/N",
    ])
        Label(
            fig[row + 1, 0],
            string(datagen);
            rotation=pi / 2,
            # `tellheight=false` is important as otherwise the plot heights are
            # adjusted to the text heights.
            tellheight=false,
        )
    end
    fullconf = merge((; DX, rate_coverage_min, K, nwalks, Nfactor), conf)
    label = replace(string(fullconf), r"\(|\)" => "", ", " => "\n")
    Label(
        fig[1, 0],
        label;
        tellheight=false,
        tellwidth=false,
        justification=:right,
    )

    Makie.trim!(fig.layout)
    display(fig)
    println()
    safesave(
        plotsdir(
            "_randomwalks",
            savename("doseveralmanytimes", fullconf, "pdf"),
        ),
        fig,
    )

    return nothing
end
