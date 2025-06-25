using Accessors
using Arrow
using BenchmarkTools
using Dates
using Distributions
using LandscapeSimple
using MGARegressors
using MLFlowUtils
using MLJ
using Random
using Serialization
using StatsBase

using AlgebraOfGraphics
import AlgebraOfGraphics: AlgebraOfGraphics
AOG = AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

using RSLModels.Intervals
using RSLModels.Models
using RSLModels.ScoresLiterate
using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.RuleSupport
using RunRSLBench.Utils
using RunRSLBench.SklearnDT

include("../../scripts/thesis/20-algorithms/configdtregressor.jl")

function DrWatson._wsave(filename, df::DataFrame, args...; kwargs...)
    return serialize(filename, df)
end

function DrWatson._wsave(filename, fig::Figure, args...; kwargs...)
    return CairoMakie.save(filename, fig)
end

const outdir = "testdtscaling"

function doit_postprocess()
    @warn "Remove Git commit and JobID here as soon as runs have been run with new data"
    (; dgps, git_dgps) = getdgps(;
        git="2e8b2da35fc8864b4abded6c5f90448e646515ec-dirty",
        jobid="704035",
    )

    DX = 9
    row = @chain dgps begin
        @rsubset :DX == DX
        sample(eachrow(_))
    end
    (; dgp, dgpmeta) = loaddgp(row, git_dgps)

    (; X, y, y_pred_dgp) = loadtrainingdata(dgpmeta)[100]
    X = Float64.(X)
    y = Float64.(y)
    y_pred_dgp = Float64.(y_pred_dgp)
    perm = randperm(nrow(X))
    X = X[perm, :]
    y = y[perm]
    y_pred_dgp = y_pred_dgp[perm]

    (Xval, yval, _) = loadtrainingdata(dgpmeta)[101]
    Xval = Float64.(Xval)
    yval = Float64.(yval)
    perm = randperm(nrow(Xval))
    Xval = Xval[perm, :]
    yval = yval[perm]

    Nmax = length(y)

    df = DataFrame()
    # for perc in [1, 2, 4, 8, 16, 32]
    for perc in [0.1, 0.5, 1, 2]
        N = ceil(Int, perc / 100 * Nmax)
        let X = (@view X[begin:N, :]), y = (@view y[begin:N])
            for ccp_alpha in [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
                for comb in ["se", "se+medianize", "ae"]
                    criterion = if occursin("se", comb)
                        "squared_error"
                    else
                        "absolute_error"
                    end
                    ext_postprocess_medianize = occursin("medianize", comb)
                    @show perc N ccp_alpha comb
                    mse = Inf
                    mae = Inf
                    mse_val = Inf
                    mae_val = Inf
                    mae_val_naive = Inf
                    time = @elapsed begin
                        @warn "Should probably tune remaining HPs and not use defaults"
                        model = DTRegressor(;
                            # These should be the fixed settings
                            # that are used through the studies.
                            max_depth=nothing,
                            max_features=nothing,
                            splitter="best",
                            min_weight_fraction_leaf=0.0,
                            # What we grid over here.
                            criterion,
                            ext_postprocess_medianize,
                            ccp_alpha,
                        )
                        mach = machine(model, X, y)
                        fit!(mach; verbosity=0)

                        # Transform final model for analysis.
                        fitresult = fitted_params(mach)
                        rsm = rsmodel(
                            Float64,
                            fitresult;
                            xmin=Float64(dgp.x_min),
                            xmax=Float64(dgp.x_max),
                        )
                        condset = rsm.conditions
                        # Number of rules including default rule(s).
                        nrules = length(condset)

                        ypred = MLJ.predict(mach, X)
                        yvalpred = MLJ.predict(mach, Xval)

                        mse = mean((y .- ypred) .^ 2)
                        mse_val = mean((yval .- yvalpred) .^ 2)
                        mse_val_naive = mean((yval .- median(y)) .^ 2)

                        mae = mean(abs.(y .- ypred))
                        mae_val = mean(abs.(yval .- yvalpred))
                        mae_val_naive = mean(abs.(yval .- median(y)))

                        medae = median(abs.(y .- ypred))
                        medae_val = median(abs.(yval .- yvalpred))
                        medae_val_naive = median(abs.(yval .- median(y)))

                        if nrules == 1
                            @show unique(ypred)
                            @show unique(yvalpred)
                            @show median(y)
                        end
                    end
                    push!(
                        df,
                        (;
                            N,
                            ccp_alpha,
                            comb,
                            criterion,
                            ext_postprocess_medianize,
                            time,
                            mse,
                            mse_val,
                            mse_val_naive,
                            mae,
                            mae_val,
                            mae_val_naive,
                            medae,
                            medae_val,
                            medae_val_naive,
                            nrules,
                        ),
                    )
                end
            end
        end
    end

    # serialize("testdtscaling_DX=$DX.jls", df)

    for metric in ["mse", "mae", "medae"]
        let df = @chain df begin
                stack(_, [Symbol("$metric"), Symbol("$(metric)_val")])
            end
            fig = draw(
                AOG.data(df) *
                mapping(;
                    layout=:ccp_alpha => nonnumeric,
                    color=:N => nonnumeric,
                ) *
                (
                    AOG.mapping(
                        :comb => sorter("ae", "se+medianize", "se") => "",
                        :value => metric;
                    ) * (
                        AOG.mapping(; linestyle=:variable) *
                        AOG.visual(Lines) +
                        AOG.mapping(; marker=:nrules => nonnumeric) *
                        AOG.visual(Scatter)
                    ) +
                    AOG.mapping(Symbol("$(metric)_val_naive")) *
                    visual(HLines; linestyle=:dot, alpha=0.5)
                );
                facet=(; linkyaxes=false),
                axis=(; xticklabelrotation=pi / 2),
            )
            dir = plotsdir("testdtscaling")
            mkpath(dir)
            CairoMakie.save("$dir/fig_metric=$(metric).pdf", fig)
        end
    end

    return nothing
end

# This was an earlier snippet that is probably fully superseded by the
# doit_postprocess above.
function compare_criteria_compute_time()
    @warn "Remove Git commit and JobID here as soon as runs have been run with new data"
    (; dgps, git_dgps) = getdgps(;
        git="2e8b2da35fc8864b4abded6c5f90448e646515ec-dirty",
        jobid="704035",
    )

    row = @chain dgps begin
        @rsubset :DX == 14
        sample(eachrow(_))
    end
    (; dgp, dgpmeta) = loaddgp(row, git_dgps)

    (; X, y, y_pred_dgp) = loadtrainingdata(dgpmeta)[100]
    Nmax = length(y)

    df = DataFrame()
    for perc in [1, 2, 4, 8, 16, 32]
        N = ceil(Int, perc / 100 * Nmax)
        let X = X[begin:N, :], y = y[begin:N]
            for criterion in ["squared_error", "absolute_error"]
                # trial = @benchmark begin
                trial = begin
                    model = DTRegressor(;
                        # criterion=$criterion,
                        criterion=criterion,
                        # This reduces the time but also makes the model worse,
                        # I guess.
                        # splitter="best",
                        # max_features=4,
                    )
                    # mach = machine(model, $X, $y)
                    mach = machine(model, X, y)
                    fit!(mach; verbosity=0)
                end
                trialmed = median(trial)
                @show N trialmed
                push!(df, (; medtime=trialmed.time, medmem=trialmed.memory))
            end
        end
    end

    Main.@infiltrate
    error("Infiltrated")
    return
end

function generate_data(n; DX=14, make_regression=false)
    if make_regression
        # Simulate sklearn.datasets.make_regression
        X = randn(n, DX)
        coef = randn(DX)
        y = X * coef .+ 0.1 * randn(n)
    else
        X = randn(n, DX)
        y = randn(n)
    end
    return (X, y)
end

function benchmark_dt_fits(; make_regression=false)
    df = DataFrame()

    ns = [10_000, 20_000, 40_000, 80_000, 160_000]
    criteria = ["absolute_error", "squared_error"]

    # Load data.
    @warn "Remove Git commit and JobID here as soon as runs have been run with new data"
    (; dgps, git_dgps) = getdgps(;
        git="2e8b2da35fc8864b4abded6c5f90448e646515ec-dirty",
        jobid="704035",
    )
    DX = 14
    row = @chain dgps begin
        @rsubset :DX == DX
        sample(eachrow(_))
    end
    (; dgp, dgpmeta) = loaddgp(row, git_dgps)
    (; X, y, y_pred_dgp) = loadtrainingdata(dgpmeta)[100]
    X = Float64.(X)
    y = Float64.(y)
    y_pred_dgp = Float64.(y_pred_dgp)
    perm = randperm(nrow(X))
    X = X[perm, :]
    y = y[perm]
    y_pred_dgp = y_pred_dgp[perm]

    @showprogress for N in ns
        # If you want to use fully random data not connected to the DGPs.
        # let X, y = generate_data(N; make_regression=make_regression)
        # X = DataFrame(X, :auto)
        let X = X[begin:N, begin:12], y = y[begin:N]

            # Copied from current HPO settings.
            K_min = 5
            K_max = min(N, 8192)
            hps_vary = (;
                # min_samples_split::Int = 2::(_ ≥ 0)
                min_samples_split=Int ∘ round ∘ mkscale_geo(
                    2,
                    min(round(Int, 0.05 * N), 50),
                ),
                # min_samples_leaf::Int = 1::(_ ≥ 0)
                min_samples_leaf=Int ∘ round ∘ mkscale_geo(
                    1,
                    min(round(Int, 0.05 * N), 50),
                ),
                # Would love to do mkscale_minmax but then it uses Floats and not
                # Ints.
                max_leaf_nodes=Int ∘ round ∘ mkscale_geo(K_min, K_max),
                # The minimum amount of impurity a node has to have to possibly split
                # it?
                # min_impurity_decrease::Float64 = 0.0::(_ ≥ 0)
                # 1.0f0 seemed too high still (visual/manual inspection).
                #
                # Do not include 0 here, always perform some during-growth
                # regularization.
                min_impurity_decrease=mkscale_geo(1.0f-6, 0.5f0),
            )

            configs = configurations(hps_vary; m=4)

            @showprogress for criterion in criteria
                @showprogress for config in configs
                    model = DTRegressor(;
                        criterion,
                        # These should be the fixed settings
                        # that are used through the studies.
                        max_depth=nothing,
                        max_features=nothing,
                        splitter="best",
                        min_weight_fraction_leaf=0.0,
                        # What we grid over here.
                        config...,
                    )

                    mach = machine(model, X, y)
                    t_start = time()
                    fit!(mach; verbosity=0)
                    t_end = time()

                    fit_time = t_end - t_start

                    row =
                        (; N, criterion, config..., fit_time, timestamp=now())

                    push!(df, row)

                    ts = Dates.format(now(), "yyyy-mm-dd-HHMMSS.sss")
                    fname = savename("benchmark_dt_fits", (; N, ts), ".jls")
                    safesave(datadir(outdir, fname), df)
                end
            end
        end
    end

    return df
end

function most_recent_file(directory::String)
    files = readdir(directory; join=true)  # join=true gives full paths
    # Filter out directories, keep only files
    files = filter(isfile, files)

    if isempty(files)
        return nothing
    end

    # Find file with most recent modification time
    return argmax(f -> stat(f).mtime, files)
end

# dt_fit_2025-06-23-154747.291_N=160000.jls was the last random data result I
# got.
function analyse(fname=nothing)
    set_mytheme!()

    df = if isnothing(fname)
        deserialize(most_recent_file(datadir(outdir)))
    else
        deserialize(datadir(outdir, fname))
    end

    @rtransform! df :fit_time = :fit_time / 60

    fig = AOG.draw(
        AOG.data(df) *
        AOG.mapping(
            :N => "N / 1000",
            :fit_time => "Duration of fit!(…) [min]";
        ) *
        (
            AOG.mapping(; color=:max_leaf_nodes, marker=:criterion) *
            AOG.visual(Scatter) +
            AOG.mapping(; group=:criterion) *
            AOG.visual(Lines; alpha=0.5, linestyle=:dash)
        );
        axis=(;
            xticks=(
                1000 .* [10, 20, 40, 80, 160],
                string.([10, 20, 40, 80, 160]),
            )
        ),
    )
    safesave(plotsdir(outdir, "fig.pdf"), fig)

    display(
        @chain df begin
            @by [:N, :criterion] begin
                :count = length(:fit_time)
                :mean_fit_time = canonicalize(
                    Millisecond(round(mean(:fit_time) .* 60 .* 1000)),
                )
            end
        end
    )

    return nothing
end
