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

# E.g. defined like this in munoz2021.
function nmae(ŷ, y)
    return sum(abs.(y .- ŷ)) / sum(abs.(y .- mean(y)))
end

function mae(ŷ, y)
    return sum(abs.(y .- ŷ)) / length(y)
end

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
    return interval
end

function onestep(rng, condset, X; rate_std, p_rmadd, xmin, xmax)
    condsetnext = MGA.mutate_all_bounds(rng, condset, rate_std, xmin, xmax)

    # Note that the size after a number of steps will be binomially distributed.
    #
    # ADD+RM=0
    # NADD+RM=-1
    # ADD+NRM=+1
    # NADD+NRM=0
    # x = let x = 10
    #     for _ in 1:100
    #         if x > 1 && rand() < 0.1
    #             x -= 1
    #         end
    #         if rand() < 0.1
    #             x += 1
    #         end
    #     end
    #     x
    # end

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
    N;
    nsteps=50,
    rate_std=0.05f0,
    p_rmadd=0.1f0,
    worse_factor=1,
    visualize=false,
)
    condset0 = dgp.conditions
    condset0_ndef = filter(c -> !c.isdefault, condset0)
    K = length(condset0_ndef)

    rngdata = Random.Xoshiro(seed + 1)
    rngwalk = Random.Xoshiro(seed + 2)

    # Generate data.
    X, y, _ = draw_data(rngdata, dgp, N)
    X_test, y_test, _ = draw_data(rngdata, dgp, 10 * N)

    # Prepare performance measurements.
    ypred_test = output_mean(dgp, X_test)
    # p(not worse than worse_factor DGP error)
    function p_nwdgpe(ypred_test_)
        return count(ypred_test_ .<= worse_factor .* ypred_test) /
               length(ypred_test)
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
    @showprogress for step in 1:nsteps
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
            for cond in condsets[idx]
                poly!(ax, cond; args_poly_condset...)
            end
        end
        display(fig)
        println()
    end

    return (; steps, Ks, dissims, ps_nwdgpe, suprbfitnesss, negaiccs), refits
end

function plotone(; conf, Ks, dissims, ps_nwdgpe, suprbfitnesss, negaiccs)
    @warn "refits is ain't used in `plotone` yet"
    nplot = length(Ks)
    fig = Figure()
    ax = Axis(fig[1, 1]; title="K")
    lines!(ax, 1:nplot, Ks[1:nplot]; label="K")
    ax = Axis(fig[1, 2]; title=L"d_X(\Psi^{(1)}, \Psi^{(2)})")
    lines!(ax, 1:nplot, dissims[1:nplot]; label=L"d_X(\Psi^{(1)}, \Psi^{(2)})")
    ax = Axis(fig[1, 3]; title="p(AE ≯ $(conf.worse_factor) DGPAE)")
    lines!(
        ax,
        1:nplot,
        ps_nwdgpe[1:nplot];
        label="p(AE ≯ $(conf.worse_factor) DGPAE)",
    )
    ax = Axis(fig[2, 1]; title="SupRB fitness")
    lines!(ax, 1:nplot, suprbfitnesss[1:nplot]; label="SupRB fitness")
    ax = Axis(fig[2, 2]; title="max(NegAICc, -100)")
    # idx_nsmall = findall(.>(-100), negaiccs)
    # idx_small = findall(.<=(-100), negaiccs)
    negaiccs_clamp = max.(negaiccs[1:nplot], -100)
    scatter!(
        ax,
        1:nplot,
        negaiccs_clamp;
        label="max(NegAICc, -100)",
        marker=ifelse.(negaiccs_clamp .> -100, '+', '.'),
        color=ifelse.(
            negaiccs_clamp .> -100,
            Makie.wong_colors()[1],
            Makie.wong_colors()[2],
        ),
    )
    return display(fig)
end

function plotmany!(ax, conf, df, field=:Ks; dfrefits=nothing)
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

    dfstats = @by df :steps begin
        :mean = mean($field)
        :median = median($field)
        :perc25 = quantile($field, 0.25)
        :perc75 = quantile($field, 0.75)
    end
    scatterlines!(ax, dfstats.steps, dfstats.mean; marker='+', linewidth=2)
    @warn "Add perc25/75 and/or median"

    if !isnothing(dfrefits)
        scatter!(ax, fill(0, nrow(dfrefits)), dfrefits[:, field])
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
    N = 50
    conf = (; nsteps=50, rate_std=0.05f0, p_rmadd=0.1f0, worse_factor=1)
    logs, refits = walk(seed, dgp, N; conf...)

    plotone(; conf, logs...)

    return nothing
end

function doonemanytimes(; DX=2, rate_coverage_min=0.8f0)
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

    N = 50
    nwalks = 20
    conf = (; nsteps=49, rate_std=0.05f0, p_rmadd=0.1f0, worse_factor=1.01)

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
    plotmany!(ax, conf, dflogs, :Ks; dfrefits=dfrefits)

    ax = Axis(fig[1, 2]; title=L"d_X(\Psi^{(1)}, \Psi^{(2)})")
    plotmany!(ax, conf, dflogs, :dissims; dfrefits=dfrefits)

    ax = Axis(fig[1, 3]; title="p(AE ≯ $(conf.worse_factor) DGPAE)")
    plotmany!(ax, conf, dflogs, :ps_nwdgpe; dfrefits=dfrefits)

    ax = Axis(fig[2, 1]; title="SupRB fitness")
    plotmany!(ax, conf, dflogs, :suprbfitnesss; dfrefits=dfrefits)

    ax = Axis(fig[2, 2]; title="max(NegAICc, -200)")
    dflogs[!, :negaiccs_clamp] = max.(dflogs.negaiccs, -200)
    plotmany!(ax, conf, dflogs, :negaiccs_clamp)

    display(fig)
    println()

    return nothing
end

function doit()
    seed = 2
    rate_coverage_min = 0.8f0

    rngmodel = Random.Xoshiro(seed)
    rngdata = Random.Xoshiro(seed + 1)
    rngwalk = Random.Xoshiro(seed + 2)

    # TODO This
    # jobid = "648728"
    # # A selection was made at this Git commit on 2025-01-20.
    # git = "0d7e7ae4d09e742f23b34394b678b57761fb2576-dirty"
    # seedcs = 1
    # seeddgp = 2
    # dgps, git_dgps =
    #     Experiments.dgps(jobid; seedcs=seedcs, seed=seeddgp, git=git)
    # Main.@infiltrate
    # error("Infiltrated")

    nsteps = 100
    nwalks = 20
    df = DataFrame()
    DX = 2

    @showprogress for _ in 1:20
        condset = getcondset(rngmodel, DX, rate_coverage_min)
        while length(condset) ∉ [1, 2, 4, 9, 20]
            condset = getcondset(rngmodel, DX, rate_coverage_min)
        end
        dgp = draw_model(rngmodel, condset)
        K = length(condset)
        for N in [20, 50, 100, 200, 400]
            # X, y, _ = draw_data(rngdata, dgp, 100)
            # X, y, _ = draw_data_perrule(rngdata, dgp, 100)
            X, y, _ = draw_data_perrule(rngdata, dgp, N; defrulequota=0.33)
            for idwalk in 1:nwalks
                push!(
                    df,
                    merge(
                        (; DX, K, N, idwalk),
                        (;
                            step=0,
                            dissim=ScoresLiterate.dissim(condset, condset, X),
                        ),
                    );
                    cols=:union,
                )
                for step in 1:nsteps
                    error("Have to mutate prev condset_ and not condset")
                    condset_ = MGA.mutate_all_bounds(
                        rngwalk,
                        condset,
                        0.0001f0,
                        dgp.x_min,
                        dgp.x_max,
                    )
                    push!(
                        df,
                        merge(
                            (; DX, K, N, idwalk, step),
                            (;
                                dissim=ScoresLiterate.dissim(
                                    condset,
                                    condset_,
                                    X,
                                ),
                            ),
                        );
                        cols=:union,
                    )
                end # for step
            end # for idwalk
        end # for N
    end

    display(
        AOG.draw(
            AOG.data(@chain df begin
                @by [:DX, :K, :N, :step] begin
                    :dissim_mean = mean(:dissim)
                end
            end) *
            # AOG.mapping(:step, :dissim_mean; color=:idwalk => AOG.nonnumeric) *
            AOG.mapping(
                :step,
                :dissim_mean;
                color=:N => AOG.nonnumeric,
                col=:DX => prettyval(:DX),
                row=:K => prettyval(:K),
            ) *
            AOG.visual(Lines);
            facet=(; linkyaxes=:none),
        ),
    )

    return nothing
end
