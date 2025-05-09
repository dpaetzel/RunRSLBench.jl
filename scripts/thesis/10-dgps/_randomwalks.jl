using AlgebraOfGraphics: AlgebraOfGraphics
const AOG = AlgebraOfGraphics
using CairoMakie
using Colors
using DrWatson
using KittyTerminalImages
using LaTeXStrings
using ProgressMeter
using Serialization

using Accessors
using BSplineKit
using DataFrames
using DataFramesMeta
using Distributions
using MLJ
using Random
using StagedFilters
using StatsBase

using RSLModels.Intervals
using RSLModels.Models
using RSLModels.ScoresLiterate
using RSLModels.Utils

using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.SklearnDT
using RunRSLBench.SupRB
using RunRSLBench.Utils

using MGARegressors
const MGA = MGARegressors

# TODO Deduplicate with compare_draw_summaries.jl
function DrWatson._wsave(filename, df::DataFrame, args...; kwargs...)
    return serialize(filename, df)
end

# TODO Deduplicate with analyse_rundton.jl
function DrWatson._wsave(filename, nt::NamedTuple, args...; kwargs...)
    return serialize(filename, nt)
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

    intervals, rate_coverage, M = draw_intervals(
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

function getcond(rng, X, minincl)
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

    # If if the `minincl` constraint isn't fulfilled, retry a few times first.
    m = elemof(X, interval)
    retries_max = 10
    retries = 0
    while count(m) < minincl && retries < retries_max
        retries += 1
        interval = draw_interval(
            rng,
            x;
            params_spread=(; a=dist.α, b=dist.β),
            spread_min=spread_min,
        )
        m = elemof(X, interval)
    end

    # If if the `minincl` constraint still isn't fulfilled, force it to be
    # fulfilled without regarding the distributions (if the constraint isn't
    # fulfilled even after retries, this means that the spreads sampled are too
    # small; instead of retrying even more, we can simply sample one
    # not-too-small spread and move on).
    if count(m) < minincl
        interval = draw_interval(rng, x, X, minincl)
    end

    return interval
end

"""
Make a step of a random walk but ensure that dissimilarity to `condset_dgp` is
increased.
"""
function onestep_incdissim(
    rng,
    condset,
    X;
    condset_dgp,
    rate_std,
    minperrule,
    retries_dissim_max,
    p_add,
    p_rm,
    xmin,
    xmax,
)
    dissim = ScoresLiterate.dissim(condset, condset_dgp, X)
    dissimnext = typemin(dissim)
    condsetnext = condset
    retries_dissim = 0
    while dissimnext < dissim && retries_dissim < retries_dissim_max
        retries_dissim += 1
        condsetnext = MGA.mutate_all_bounds(rng, condset, rate_std, xmin, xmax)

        # While there are conditions that match less than 2 data points, retry
        # bound mutation. This is ugly and expensive but for the purposes of this
        # simulation I don't care.
        M = elemof(X, condsetnext)
        retries_max = 200
        retries = 0
        while any(count.(eachcol(M)) .< minperrule) && retries < retries_max
            retries += 1
            condsetnext =
                MGA.mutate_all_bounds(rng, condset, rate_std, xmin, xmax)
            M = elemof(X, condsetnext)
        end
        if retries >= retries_max
            @warn "Failed to find a dissim monotonous condset fulfilling minperrule=2"
            condsetnext = condset
        end

        if length(condsetnext) > 1 && rand(rng) < p_rm
            idx = rand(rng, eachindex(condsetnext))
            deleteat!(condsetnext, idx)
        end

        if rand(rng) < p_add
            cond = getcond(rng, X, minperrule)
            push!(condsetnext, cond)
        end

        dissimnext = ScoresLiterate.dissim(condsetnext, condset_dgp, X)
    end

    return condsetnext
end

function onestep(rng, condset, X; rate_std, p_rmadd, xmin, xmax, minperrule)
    condsetnext = MGA.mutate_all_bounds(rng, condset, rate_std, xmin, xmax)

    # While there are conditions that match less than 2 data points, retry
    # bound mutation. This is ugly and expensive but for the purposes of this
    # simulation I don't care.
    M = elemof(X, condsetnext)
    retries_max = 200
    retries = 0
    while any(count.(eachcol(M)) .< minperrule) && retries < retries_max
        retries += 1
        condsetnext = MGA.mutate_all_bounds(rng, condset, rate_std, xmin, xmax)
        M = elemof(X, condsetnext)
    end
    if retries >= retries_max
        condsetnext = condset
    end

    if length(condsetnext) > 1 && rand(rng) < p_rmadd
        idx = rand(rng, eachindex(condsetnext))
        deleteat!(condsetnext, idx)
    end

    if rand(rng) < p_rmadd
        cond = getcond(rng, X, minperrule)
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
    visualize=false,
    factor_Ntest=20,
    minperrule=2,
    verbose=false,
    # Parameters for steps monotonic wrt metric.
    monotonous=true,
    retries_dissim_max=100,
    p_add=5 / retries_dissim_max,
    p_rm=min(4 * p_add, 0.5),
    # SupRB computes `max_genome_length` statically from hyperparameters as
    # `n_rules * n_iter .+ n_initial_rules` and values I'm using are `4 * 40 +
    # 0` which are the defaults with a higher `n_iter`.
    max_genome_length=4 * 40 + 0,
)
    condset0 = dgp.conditions
    condset0_ndef = filter(c -> !c.isdefault, condset0)
    K = length(condset0_ndef)
    N = datagen.Nfactor * 2^dimensions(dgp)

    rngdata = Random.Xoshiro(seed + 1)
    rngwalk = Random.Xoshiro(seed + 2)

    # Generate data.
    if datagen.type == :uniform
        verbose && @info "seed=$seed: X, y, M = draw_data(…)"
        X, y, M = draw_data(rngdata, dgp, N; minperrule)
        verbose && @info "seed=$seed: X_test, y_test, _ = draw_data(…)"
        X_test, y_test, _ =
            draw_data(rngdata, dgp, factor_Ntest * N; minperrule)
    else
        error("datagen.type not supported")
    end
    # Disabled due to flaws, see Zettel.
    # elseif datagen.type == :perrule
    #     X, y, _ = draw_data_perrule(
    #         rngdata,
    #         dgp,
    #         N;
    #         defrulequota=datagen.defrulequota,
    #         minperrule=2,
    #     )
    #     X_test, y_test, _ = draw_data_perrule(
    #         rngdata,
    #         dgp,
    #         factor_Ntest * N;
    #         defrulequota=datagen.defrulequota,
    #         minperrule=2,
    #     )
    # end

    # Fitness function configuration.
    negaicc = MGA.mkffunc(MGA.NegAICFitness(X_test, y_test))

    # Perform a refit of the initial model to gauge the influence of the
    # refitting on the metrics.
    verbose && @info "seed=$seed: dgp_refit, _ = fitmodel(…)"
    dgp_refit, _ = fitmodel(condset0_ndef, X, y)
    refits = (;
        Ks=K,
        dissims=ScoresLiterate.dissim(condset0, dgp_refit.conditions, X),
        maes=mae(output_mean(dgp_refit, X_test), y_test),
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
    mae_dgp = mae(output_mean(dgp, X_test), y_test)
    # maes::Vector{Float32} = [mae_dgp]
    maes::Vector{Float32} = [refits.maes]
    suprbfitnesss::Vector{Float32} =
        [suprbfitness(dgp, X_test, y_test, max_genome_length)]
    negaiccs::Vector{Float32} = [negaicc(dgp)]

    condsetcurr_ndef = deepcopy(condset0_ndef)
    verbose && print("Steps: ")
    for step in 1:nsteps
        verbose && print("$step ")
        # Make a step.
        condsetcurr_ndef = if monotonous
            onestep_incdissim(
                rngwalk,
                condsetcurr_ndef,
                X;
                condset_dgp=condset0_ndef,
                rate_std,
                minperrule,
                retries_dissim_max,
                p_add,
                p_rm,
                xmin=dgp.x_min,
                xmax=dgp.x_max,
            )
        else
            onestep(
                rngwalk,
                condsetcurr_ndef,
                X;
                rate_std,
                p_rmadd,
                minperrule,
                xmin=dgp.x_min,
                xmax=dgp.x_max,
            )
        end

        modelcurr, _ = fitmodel(condsetcurr_ndef, X, y)
        condsetcurr = modelcurr.conditions

        # Log step.
        push!(condsets_ndef, condsetcurr_ndef)
        push!(steps, step)
        push!(Ks, length(condsetcurr_ndef))
        push!(dissims, ScoresLiterate.dissim(condset0, condsetcurr, X);)
        push!(maes, mae(output_mean(modelcurr, X_test), y_test))
        push!(
            suprbfitnesss,
            suprbfitness(modelcurr, X_test, y_test, max_genome_length),
        )
        push!(negaiccs, negaicc(modelcurr))
    end # for step
    verbose && println(".")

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

    return (; steps, Ks, dissims, maes, suprbfitnesss, negaiccs), refits
end

function plotone(; conf, steps, Ks, dissims, suprbfitnesss, negaiccs)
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
    smoothen::Bool=false,
    marktransition::Bool=false,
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

    # if smoothen > 1
    #     for name in filter(!=("steps"), names(dfstats))
    #         v = dfstats[:, name]
    #         # Adaptive window.
    #         # v_smooth = vcat(
    #         #     [
    #         #         mean(v[1:idx]) for
    #         #         idx in first(eachindex(v), min(smoothen, length(v)))
    #         #     ],
    #         #     [
    #         #         mean(v[(idx - smoothen + 1):idx]) for
    #         #         idx in eachindex(v)[(smoothen + 1):end]
    #         #     ],
    #         # )
    #         # dfstats[:, name] = v_smooth
    #         # Padding. Seems the least weird.
    #         v_ = vcat(fill(v[1], smoothen - 1), v)
    #         v_smooth = [
    #             mean(v_[(idx - smoothen + 1):idx]) for
    #             idx in eachindex(v_)[smoothen:end]
    #         ]
    #         dfstats[:, name] = v_smooth
    #         # Savitzky-Golay preserves moments.
    #         # width = 11
    #         # v_ = vcat(fill(v[1], width), v)
    #         # v_smooth = similar(v_)
    #         # smooth!(SavitzkyGolayFilter{div(width - 1, 2),2}, v_, v_smooth)
    #         # dfstats[:, name] = v_smooth[(width + 1):end]
    #     end
    # end

    steps = disallowmissing(dfstats.steps)
    stat = disallowmissing(dfstats[:, summary])
    scat = nothing
    if smoothen
        scat = scatter!(ax, steps, stat; marker='+')

        λ = 2.0
        spl = BSplineKit.fit(float(steps), stat, λ)
        lines!(ax, steps, spl; linewidth=2, color=scat.color)

        # Find first point at which the first derivative lies within the 80% HDI of
        # derivative values achieved.
        #
        # Compute first derivative
        D1f = Derivative(1) * spl
        # Eval at the points.
        d1f = D1f.(steps)
        perc10, perc90 = quantile(d1f, 0.1), quantile(d1f, 0.9)

        if marktransition
            window_min = 5
            idx_window = let window_current = 0
                out = -1
                for idx in eachindex(d1f)
                    if perc10 <= d1f[idx] <= perc90
                        window_current += 1
                        if window_current == window_min
                            out = idx - window_min
                            break
                        end
                    else
                        window_current = 0
                    end
                end
                out
            end

            vlines!(
                ax,
                steps[idx_window];
                color=scat.color,
                linestyle=:dash,
                alpha=0.7,
            )
        end
    else
        scat = scatterlines!(ax, steps, stat; marker='+', linewidth=2)
    end

    if iqr
        rangebars!(
            ax,
            steps,
            disallowmissing(dfstats.perc25),
            disallowmissing(dfstats.perc75);
            # alpha=… does not work, it's a known Makie problem
            color=alphacolor(color(scat.color[]), 0.5),
            # whiskerwidth = 10
        )
    end

    if !isnothing(dfrefits)
        scatter!(ax, fill(0, nrow(dfrefits)), dfrefits[:, field])
    end

    return ax
end

function plot_nwalks_ndgps!(
    ax,
    conf,
    df,
    field=:Ks;
    smoothen::Bool=false,
    marktransition::Bool=false,
)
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
                (; smoothen, marktransition)...,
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
    conf = (; nsteps=50, rate_std=0.05f0, p_rmadd=0.1f0, factor_Ntest=20)
    datagen = (; type=:uniform, Nfactor=50)
    logs, refits = walk(seed, dgp, datagen; conf..., visualize=true)

    plotone(; conf, logs...)

    return nothing
end

"""
For the given `DX` and `rate_coverage_min`, get the DGP which is the median with
respect to `rate_overlap` and then perform `nwalks` random walks with the given
`Nfactor`.
"""
function frommedian(nwalks, Nfactor; DX=2, rate_coverage_min=0.8f0)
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

    conf = (; nsteps=49, rate_std=0.05f0, p_rmadd=0.1f0, factor_Ntest=20)

    dflogs = DataFrame()
    dfrefits = DataFrame()
    for idwalk in 1:nwalks
        logs, refits = walk(idwalk, dgp, (; type=:uniform, Nfactor); conf...)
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

    ax = Axis(fig[2, 1]; title="SupRB fitness")
    plot_nwalks_1dgp!(ax, conf, dflogs, :suprbfitnesss; dfrefits=dfrefits)

    ax = Axis(fig[2, 2]; title="NegAICc/N")
    dflogs[!, :negaiccs_over_N] = dflogs.negaiccs ./ (Nfactor .* 2^DX)
    plot_nwalks_1dgp!(ax, conf, dflogs, :negaiccs_over_N)

    display(fig)
    println()

    return nothing
end

"""
Mutate just the bounds of a single randomly drawn condition.
"""
function mutatesingle(;
    seed=1,
    rate_std=0.02f0,
    nsteps=49,
    DX=2,
    Nfactor=50,
    rate_coverage_min=0.8f0,
)
    rng = Random.Xoshiro(seed)
    xmin, xmax = 0.0f0, 1.0f0

    N = Nfactor * 2^DX
    X = convert.(Float32, rand(rng, DX, N))

    cond0 = getcond(rng, X, 2)

    N_coverage = 128 * DX^2
    X_coverage = convert.(Float32, rand(rng, DX, N_coverage))
    rate_coverage = count(elemof(X_coverage, cond0)) / N_coverage
    # Enforce coverage. Note that this differs from
    while rate_coverage < rate_coverage_min
        cond0 = getcond(rng, X, 2)
        rate_coverage = count(elemof(X_coverage, cond0)) / N_coverage
    end
    @show rate_coverage

    m0 = elemof(X, cond0)
    nmatch0 = count(m0) / N

    # Let's build a condset from that singular condition so that we can
    # understand MAE behaviour better.
    dgp = draw_model(rng, [cond0])
    y = output(rng, dgp, X)
    X_test, y_test, _ = draw_data(rng, dgp, 10 * N)
    mae0 = mae(output_mean(dgp, X_test), y_test)

    log = []

    nwalks = 30
    @showprogress for idwalk in 1:nwalks
        push!(
            log,
            (;
                idwalk,
                step=0,
                nmatch=nmatch0,
                diffnmatch=0.0f0,
                n_addmatch=0.0f0,
                n_rmmatch=0.0f0,
                n_eqmatch=1.0f0,
                mae=mae0,
            ),
        )

        cond = deepcopy(cond0)
        for step in 1:nsteps
            condnext =
                only(MGA.mutate_all_bounds(rng, [cond], rate_std, xmin, xmax))
            # While there the condition matches less than 2 data points, retry bound
            # mutation. This is ugly and expensive but for the purposes of this
            # simulation I don't care.
            m = elemof(X, condnext)
            while count(m) < 2
                condnext = only(
                    MGA.mutate_all_bounds(rng, [cond], rate_std, xmin, xmax),
                )
                m = elemof(X, condnext)
            end

            # Number of data points that the original condition matched but the
            # new condition does not and vice versa.
            n_addmatch = count(.!m .&& m0) / N
            n_rmmatch = count(m .&& .!m0) / N
            n_eqmatch = count((m .&& m0) .|| (.!m .&& .!m0)) / N

            cond = condnext
            nmatch = count(m) / N
            diffnmatch = nmatch - log[end].nmatch

            dgp, _ = fitmodel([cond], X, y)

            push!(
                log,
                (;
                    idwalk,
                    step,
                    nmatch,
                    diffnmatch,
                    n_addmatch,
                    n_rmmatch,
                    n_eqmatch,
                    mae=mae(output_mean(dgp, X_test), y_test),
                ),
            )
        end
    end

    df = DataFrame(log)

    # Plot number of data points added/removed to matching (without relating to
    # the original condition).
    fig = Figure()
    ax = Axis(fig[1, 1])
    for idwalk in sort(unique(df.idwalk))
        df_ = @subset df :idwalk .== idwalk
        scatterlines!(
            ax,
            df_.step,
            df_.diffnmatch;
            marker='+',
            color=:grey,
            alpha=0.2,
        )
    end

    label = replace(
        string((; seed, rate_std, DX, Nfactor)),
        r"\(|\)" => "",
        # ", " => "\n",
    )
    Label(fig[0, 1], label; tellwidth=false)

    dfstats = @by df :step begin
        :mean_diffnmatch = mean(:diffnmatch)
        :median_diffnmatch = median(:diffnmatch)
    end
    scatterlines!(ax, dfstats.step, dfstats.mean_diffnmatch; marker='+')
    display(fig)
    println()

    # Plot number of data points added/removed to matching related to the
    # original condition.
    fig = Figure()
    ax_add =
        Axis(fig[1, 1]; title="% matched data points not matched by orig cond")
    ax_rm =
        Axis(fig[1, 2]; title="% unmatched data points matched by orig cond")
    ax_eq =
        Axis(fig[2, 1]; title="% data points that both agree to (not) match")
    ax_mae = Axis(fig[2, 2]; title="MAE")
    for idwalk in sort(unique(df.idwalk))
        df_ = @subset df :idwalk .== idwalk
        scatterlines!(
            ax_add,
            df_.step,
            df_.n_addmatch;
            marker='+',
            color=:grey,
            alpha=0.2,
        )
        scatterlines!(
            ax_rm,
            df_.step,
            df_.n_rmmatch;
            marker='+',
            color=:grey,
            alpha=0.2,
        )
        scatterlines!(
            ax_eq,
            df_.step,
            df_.n_eqmatch;
            marker='+',
            color=:grey,
            alpha=0.2,
        )
        scatterlines!(
            ax_mae,
            df_.step,
            df_.mae;
            marker='+',
            color=:grey,
            alpha=0.2,
        )
    end

    label = replace(
        string((; seed, rate_std, DX, Nfactor)),
        r"\(|\)" => "",
        # ", " => "\n",
    )
    Label(fig[0, 1], label; tellwidth=false)

    dfstats = @by df :step begin
        :mean_n_addmatch = mean(:n_addmatch)
        :mean_n_rmmatch = mean(:n_rmmatch)
        :mean_n_eqmatch = mean(:n_eqmatch)
        :mean_mae = mean(:mae)
    end
    scatterlines!(ax_add, dfstats.step, dfstats.mean_n_addmatch; marker='+')
    scatterlines!(ax_rm, dfstats.step, dfstats.mean_n_rmmatch; marker='+')
    scatterlines!(ax_eq, dfstats.step, dfstats.mean_n_eqmatch; marker='+')
    scatterlines!(ax_mae, dfstats.step, dfstats.mean_mae; marker='+')

    display(current_figure())
    println()

    return nothing
end

"""
Main workhorse for this study.
"""
function getorwalk(;
    jobid=-1,
    nwalks=30,
    verbose=false,
    dirprefix="data/10-dgps/_randomwalks",
    # DGP options
    idxdgps::Union{Int,Nothing}=nothing,
    DX=2,
    rate_coverage_min=0.8f0,
    K=2,
    # Data options
    minperrule=2,
    factor_Ntest=10,
    # Random walk options
    nsteps=99,
    p_rmadd=0.2f0,
    rate_std=0.05f0,
    reload=false,
    monotonous=true,
    retries_dissim_max=100,
    p_add=5 / retries_dissim_max,
    p_rm=min(4 * p_add, 0.5),
    # SupRB computes `max_genome_length` statically from hyperparameters as
    # `n_rules * n_iter .+ n_initial_rules` and values I'm using are `4 * 40 +
    # 0` which are the defaults with a higher `n_iter`.
    max_genome_length=4 * 40 + 0,
)
    git_dgp = "1916e90dde807ffaf70291923f618ffca697c994-dirty"
    jobid_dgp = "657231"
    dfdgps, _ = Experiments.dgps(jobid_dgp; git=git_dgp)

    # Add a shorter DGP ID and ensure it's unique.
    @transform! dfdgps :id = first.(:sha, 6)
    @assert length(unique(dfdgps.id)) == nrow(dfdgps)

    if !isnothing(idxdgps)
        groups = @groupby dfdgps [:DX, :rate_coverage_min, :K]
        @info "Selecting group $idxdgps of $(length(groups))"
        dfdgps = groups[idxdgps]
    else
        @warn "Using explicit specification of DX/rcm/K …"
        # Filter 2D DGPs with rcm=0.8.
        dfdgps = @subset dfdgps $"DX" .== DX .&&
                       $"rate_coverage_min" .== rate_coverage_min .&&
                       $"K" .== K
    end

    @info unique(@select dfdgps :DX :rate_coverage_min :K)
    attrsdgp = merge(
        NamedTuple(
            pairs(unique(@select dfdgps :DX :rate_coverage_min :K)[begin, :]),
        ),
        (; git=git_dgp, jobid=jobid_dgp, idxdgps),
    )

    conf = (;
        nsteps,
        p_rmadd,
        rate_std,
        factor_Ntest,
        minperrule,
        monotonous,
        retries_dissim_max,
        p_add,
        p_rm,
        max_genome_length,
    )

    datagens = [
        (; Nfactor=5, type=:uniform),
        (; Nfactor=10, type=:uniform),
        (; Nfactor=20, type=:uniform),
        (; Nfactor=50, type=:uniform),
        (; Nfactor=80, type=:uniform),
    ]

    params = (; attrsdgp, nwalks, conf, datagens)

    h4sh = hash(params)

    fpath =
        dirprefix *
        "/" *
        savename("dflog,params", (; hash=h4sh, idxdgps, jobid), "jls")
    @info "Serialization path is $fpath ."

    (; dflog, params) = if !reload && isfile(fpath)
        @info "Deserializing existing DataFrame …"
        out = deserialize(fpath)
        @assert params == out.params
        out
    else
        if reload
            @info "Reload requested, performing random walks …"
        else
            @info "Serialized DataFrame not found, performing random walks …"
        end
        dflog_ = DataFrame()
        @showprogress for datagen in datagens
            for row in eachrow(dfdgps)
                for idwalk in 1:nwalks
                    verbose &&
                        @info "Walk $idwalk/$nwalks $datagen on DGP $(row.id)"
                    try
                        logs, refits = walk(
                            idwalk,
                            row.dgp,
                            datagen;
                            verbose,
                            conf...,
                        )
                        dflogs_ = DataFrame(logs)
                        dflogs_[!, :idwalk] = fill(idwalk, nrow(dflogs_))
                        dflogs_[!, :iddgp] = fill(row.id, nrow(dflogs_))
                        for (key, value) in pairs(datagen)
                            dflogs_[!, key] = fill(value, nrow(dflogs_))
                        end
                        append!(dflog_, dflogs_; cols=:union)
                    catch e
                        if occursin(
                            r"^minperrule=.* constraint unfulfillable for .*$",
                            e.msg,
                        )
                            @warn "DX=$(row.DX), K=$(row.K), " *
                                  "rcm=$(row.rate_coverage_min): " *
                                  "Walk $idwalk: Skipping due to " *
                                  "unfulfillable data constraints."
                            push!(
                                dflog_,
                                merge(
                                    (; idwalk, iddgp=row.id, skipped=true),
                                    datagen,
                                );
                                cols=:union,
                            )
                            continue
                        elseif occursin(
                            r"Cannot draw more samples without replacement.",
                            e.msg,
                        )
                            @warn "DX=$(row.DX), K=$(row.K), " *
                                  "rcm=$(row.rate_coverage_min): " *
                                  "Walk $idwalk: Skipping due to " *
                                  "difficult to fulfil data constraints."
                            push!(
                                dflog_,
                                merge(
                                    (; idwalk, iddgp=row.id, skipped=true),
                                    datagen,
                                );
                                cols=:union,
                            )
                            continue
                        else
                            rethrow()
                        end
                    end
                end
            end
        end
        out = (; dflog=dflog_, params)
        safesave(fpath, out)
        out
    end

    return (; dflog, params)
end

function plotperdatagen(dflog, params; smoothen=true)
    fig = Figure(; size=(1920, 1080))
    axs = Dict()
    for (col, datagen) in enumerate(params.datagens)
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

        if any(ismissing, dflog_.steps)
            @warn "$datagen has missing walks, skipping …"
            for row in 2:6
                Label(
                    fig[row, col],
                    "walks missing";
                    rotation=pi / 10,
                    tellheight=false,
                    padding=(20, 20, 0, 0),
                )
            end
            continue
        end

        ax = Axis(fig[2, col])#; title="K")
        plot_nwalks_ndgps!(ax, params.conf, dflog_, :Ks)
        push!(get!(axs, :Ks, []), ax)

        ax = Axis(fig[3, col])#; title=L"d_X(\Psi^{(1)}, \Psi^{(2)})")
        plot_nwalks_ndgps!(
            ax,
            params.conf,
            dflog_,
            :dissims;
            (; smoothen, marktransition=false)...,
        )
        push!(get!(axs, :dissims, []), ax)

        ax = Axis(fig[4, col])#; title=L"d_X(\Psi^{(1)}, \Psi^{(2)})")
        plot_nwalks_ndgps!(
            ax,
            params.conf,
            dflog_,
            :maes;
            (; smoothen, marktransition=false)...,
        )
        push!(get!(axs, :maes, []), ax)

        ax = Axis(fig[5, col])#; title="SupRB fitness")
        plot_nwalks_ndgps!(
            ax,
            params.conf,
            dflog_,
            :suprbfitnesss;
            (; smoothen, marktransition=false)...,
        )
        push!(get!(axs, :suprbfitness, []), ax)

        ax = Axis(fig[6, col])#; title="NegAICc/N")
        dflog_[!, :negaiccs_over_N] =
            dflog_.negaiccs ./ (datagen.Nfactor .* 2^params.attrsdgp.DX)
        plot_nwalks_ndgps!(
            ax,
            params.conf,
            dflog_,
            :negaiccs_over_N;
            (; smoothen, marktransition=false)...,
        )
        push!(get!(axs, :negaiccs_over_N, []), ax)
    end

    for v in values(axs)
        linkyaxes!(v...)
    end

    str_smooth = smoothen ? " (smooth)" : ""
    for (row, datagen) in enumerate([
        "K",
        L"d_X(\Psi^{(1)}, \Psi^{(2)}) \text{%$str_smooth}",
        "MAE $str_smooth",
        "SupRB fitness mgl=$(params.conf.max_genome_length) $str_smooth",
        "NegAICc/N $str_smooth",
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
    label = replace(string(params), r"\(|\)" => "", ", " => "\n")
    Label(
        fig[1, 0],
        label;
        # tellheight=false,
        tellwidth=true,
        justification=:right,
        padding=(0, 10, 0, 0),
    )

    Makie.trim!(fig.layout)
    display(fig)
    println()
    safesave(
        plotsdir(
            "_randomwalks",
            savename("doseveralmanytimes", params, "pdf"),
        ),
        fig,
    )

    return nothing
end

function analyse(jobid, dirprefix="data/10-dgps/_randomwalks"; testonly=false)
    fnames =
        filter(fname -> occursin("jobid=$jobid", fname), readdir(dirprefix))
    fpaths = dirprefix .* "/" .* fnames

    dflogs = DataFrame()
    for fpath in (testonly ? first(fpaths, 10) : fpaths)
        (; dflog, params) = deserialize(fpath)
        params_ = Dict()
        for (k, v) in pairs(params)
            params_[k] = v
            # Extract NamedTuples for convenience.
            if v isa NamedTuple
                merge!(params_, prefixdict(v, string(k) * "."))
            end
        end
        # Super ugly but don't wanna waste time with a nicer solution rn.
        for (k, v) in params_
            dflog[!, k] = fill(v, nrow(dflog))
        end

        append!(dflogs, dflog; cols=:union)
    end

    # Higher vs lower K.

    Main.@infiltrate
    error("Infiltrated")

    return nothing
end

"""
Try to find mutation rates that make dissim behave similarly for different DX.

Unfinished.
"""
function autoconf_mutation_strength(rng, DX, nsteps=1; minperrule=2)
    @warn "This works per se but does not yield usable results so far"
    xmin, xmax = 0.0f0, 1.0f0
    Nfactor = 50
    N = Nfactor * 2^DX
    X = convert.(Float32, rand(rng, DX, N))

    retries_dissim_max = 200
    dissims = Dict()
    # rates_std = [1.0f0 / 2^DX]
    rates_std = [1.0f0 / N]
    for rate_std in rates_std
        dissims[rate_std] = []

        # Do this for a certain number of random conditions.
        @showprogress for _ in 1:1000
            cond = getcond(rng, X, minperrule)
            condset0_ndef = [cond]
            condset_ndef = condset0_ndef
            for _ in 1:nsteps
                condset_ndef_ = onestep_incdissim(
                    rng,
                    condset_ndef,
                    X;
                    condset_dgp=condset0_ndef,
                    rate_std,
                    minperrule,
                    retries_dissim_max,
                    p_add=0.0f0,
                    p_rm=0.0f0,
                    xmin=xmin,
                    xmax=xmax,
                )
                # If one of the steps is actually a non-step (this happens e.g.
                # if the minperrule condition is difficult to fufil), discard
                # this walk in the next step.
                if condset_ndef_ == condset_ndef
                    @warn "Break"
                    condset_ndef = condset0_ndef
                    break
                else
                    condset_ndef = condset_ndef_
                end
            end
            if condset_ndef == condset0_ndef
                @warn "Skipping cond for which no dissim monotonous successor " *
                      "with minperrule=$minperrule could be found"
                continue
            else
                push!(
                    dissims[rate_std],
                    ScoresLiterate.dissim(condset0_ndef, condset_ndef, X),
                )
            end
        end
    end

    fig = Figure(;)
    idxs = gridindices(length(rates_std); ncolumns=1)
    for (idx, (rate_std, v)) in zip(idxs, (sort(pairs(dissims))))
        mean_dissims = round(mean(v); sigdigits=2)
        mean_dissims = round(mean(filter(>(0.0), v)); sigdigits=2)
        ax = Axis(
            fig[idx...];
            title=L"DX=%$DX,\ nsteps=%$nsteps,\ \sigma = %$rate_std,\ \mathbb{E}[dissim]=%$mean_dissims",
        )
        hist!(ax, v; bins=30)
    end
    linkxaxes!(fig.content...)
    display(fig)
    println()
    Main.@infiltrate
    error("Infiltrated")

    return nothing
end
