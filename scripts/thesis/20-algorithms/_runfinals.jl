using Accessors
using Arrow
using Dates
using Distributions
using LandscapeSimple
using LibGit2
using MGARegressors
using MLFlowUtils
using MLJ
using Random
using Serialization
using StatsBase

using AlgebraOfGraphics
using CairoMakie
using KittyTerminalImages
using LaTeXStrings

using RSLModels.AbstractModels
using RSLModels.Intervals
using RSLModels.Models
using RSLModels.Models.Serialization
using RSLModels.ScoresLiterate
using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.RuleSupport
using RunRSLBench.Utils

include("configdtregressor.jl")
include("configmga.jl")
include("configsuprb.jl")
include("configxcsf.jl")

struct NullMLF end
MLFlowUtils.logmetric(::NullMLF, args...) = nothing
MLFlowUtils.logartifact(::NullMLF, args...) = nothing
MLFlowUtils.logbatch(::NullMLF, args...) = nothing
MLFlowUtils.settag(::NullMLF, args...) = nothing
MLFlowUtils.runmlf(f, mlf::NullMLF, args...; kwargs...) =
    f(mlf, nothing, nothing)

function startseed(dict)
    seeddatas = sort(collect(keys(dict)))
    seeddata_start = first(seeddatas)
    # Make sure that seeddata_start has the semantics we expect (i.e. that
    # it is the first of successive seeds).
    if seeddatas != seeddata_start:((seeddata_start + length(seeddatas)) - 1)
        seeddata_start = nothing
    end
    return seeddata_start
end

function modeltype(alg)
    return if alg == "XCSF"
        XCSF
    elseif alg == "SupRB"
        SupRB
    elseif alg == "DT"
        DTRegressor
    elseif alg == "MGA"
        MGARegressor
    else
        error("unsupported model type: $alg")
    end
end

"""
Output HPO DGP indices that are part of the prestudy DGPs. (Needed that for
repairing stuff.)
"""
function idxs_prestudy()
    (dfpr, _) = prestudy_dgps()
    (df, _) = hpo_dgps()

    @transform! df $"idx" = 1:nrow(df)

    @rsubset! df $"seeddgp" ∈ dfpr.var"seeddgp" && $"sha" ∈ dfpr.var"sha"

    return join(df.idx, ",")
end

function hpvarynames(alg, variant)
    return collect(
        propertynames(hpsvary(modeltype(alg), variant, (;), 1, 1).hps_vary),
    )
end

function _runfinals(
    idx_dgp::Int,
    alg::String,
    variant::String="";
    nreps::Int=5,
    idx_rep_start::Int=1,
    largerN::Bool=false,
    name_run::String="",
    nomlflow::Bool=false,
)
    set_mytheme!()

    # Load DGP metadata and training data.
    (; dgp, dgpmeta) = hpo_dgp(idx_dgp)
    datas = loadtrainingdata(dgpmeta)
    seedtrain = 100
    (; X, y, y_pred_dgp) = datas[seedtrain]
    seedtrain = string(seedtrain)
    Norig = length(y)
    if largerN
        append!(X, datas[101].X)
        y = copy(y)
        append!(y, datas[101].y)
        y_pred_dgp = copy(y_pred_dgp)
        append!(y_pred_dgp, datas[101].y_pred_dgp)
        seedtrain *= "∪101"
    end
    N = length(y)
    DX = dgpmeta.DX
    @info "" DX largerN N nreps

    type_model = modeltype(alg)

    # HPO used `N` to set fixed algorithm hyperparameters. Despite `largerN`, we
    # use the same hyperparameters as in HPO (HPO was performed only on the
    # smaller `N`).
    hps_fixed = hpsfixed(type_model, variant, Norig, DX; testonly=false)

    # Get the hyperparameters that are configured to vary in HPO.
    hps = hpvarynames(alg, variant)
    # Add MLFlow's prefix to the params.
    hps = "params.alg." .* string.(hps)
    # Retrieve ALL algorithm's top configs for all datasets.
    dftopconfigs = DataFrame(Arrow.Table(Experiments.fpath_dftop))
    hps_vary_top = @chain dftopconfigs begin
        @rsubset $"params.algorithm" == alg &&
                 $"params.variant" == variant &&
                 $"params.dgp.seeddgp" == dgpmeta.seeddgp &&
                 $"params.dgp.sha_condset" == dgpmeta.sha_condset &&
                 # HPO was performed exclusively on training dataset 100.
                 $"params.run.seedtrain" == 100
        @select Cols(hps)
        only
        NamedTuple
    end
    # Remove MLflow prefix.
    hps_vary_top = NamedTuple(
        Symbol(replace(string(k), r"^params\.alg\." => "")) => v for
        (k, v) in pairs(hps_vary_top)
    )

    name_exp = "finals"
    @info "" name_exp

    mlf = if nomlflow
        NullMLF()
    else
        url = if gethostname() == "anaxagoras"
            "http://localhost:5001/api"
        else
            "http://localhost:5000/api"
        end
        getmlf(; url)
    end

    # Check what has already been run.
    mlfexp = getexperiment(mlf, name_exp)
    dfalreadyrun = Utils.searchrunsdf(
        mlf,
        mlfexp;
        filter="tags.status = \"usable\" " *
               "AND params.dgp.seeddgp = \"$(dgpmeta.seeddgp)\" " *
               "AND params.dgp.sha_condset = \"$(dgpmeta.sha_condset)\" " *
               "AND params.algorithm = \"$alg\" " *
               "AND params.variant = \"$variant\" ",
    )

    # I've retrofitted the largerN stuff and thus some runs may not have the
    # field yet.
    if !isempty(dfalreadyrun)
        # If it's not in there, it's considered to be false.
        if "params.run.largerN" ∉ names(dfalreadyrun)
            dfalreadyrun[!, "params.run.largerN"] .= "false"
        end

        # Replace missings by the same string (missing means the option did not
        # exist yet, hence false).
        @rtransform! dfalreadyrun $"params.run.largerN" =
            coalesce($"params.run.largerN", "false")

        # Parse the strings.
        @rtransform! dfalreadyrun $"params.run.largerN" =
            parse(Bool, $"params.run.largerN")
    end

    # Validate HPs.
    allsettings = Dict(
        p => getproperty(type_model(), p) for p in propertynames(type_model())
    )
    configuredsettings = Dict(pairs(merge(hps_fixed, hps_vary_top)))
    unconfiguredsettings = Dict(
        k => allsettings[k] for
        k in setdiff(keys(allsettings), keys(configuredsettings))
    )
    if keys(allsettings) != keys(configuredsettings)
        let prettydict(d) =
                join(sort(["- $k = $v" for (k, v) in pairs(d)]), "\n")
            @warn "Not all hyperparameters were configured " *
                  "explictly.\n" *
                  "You DID configure these:\n" *
                  prettydict(configuredsettings) *
                  "\n" *
                  "You did NOT configure these " *
                  "(default values used, note that :rng will be " *
                  "overwritten):\n" *
                  prettydict(unconfiguredsettings)
        end
    end
    # RNG will be overwritten below.
    # delete!(unconfiguredsettings, :rng)

    for idx_rep in idx_rep_start:(idx_rep_start + nreps - 1)
        # Skip if this exact largerN/idx_rep combo was already
        # run for this algorithm/variant/DGP combo.
        #
        # If there are no runs then there are no columns and the
        # @rsubset fails.
        if !isempty(dfalreadyrun)
            existing =
                @rsubset dfalreadyrun $"params.run.largerN" == largerN &&
                                      $"params.run.idx_rep" == idx_rep
            if nrow(existing) == 1
                @info "Skipping configuration already marked usable."
                continue
            elseif nrow(existing) > 1
                @error "Configuration was marked usable already more " *
                       "than once, should investigate!"
                continue
            end
        end

        runmlf(
            mlf,
            name_exp;
            name_run,
            check_gitdirty=false,
            rerun=true,
            # Log DGP metadata.
            prefixnt(dgpmeta, "dgp.")...,
            # Log run-specific parameters.
            prefixnt((; seedtrain, idx_rep, largerN), "run.")...,
            # Now all the fixed and tunable parameters.
            algorithm=alg,
            variant,
            prefixnt(hps_fixed, "alg.fixed.")...,
            prefixnt(unconfiguredsettings, "alg.fixed.")...,
            prefixnt(hps_vary_top, "alg.")...,
            # prefixnt(info, "info.")...,
            # Simplify grouping the results by config.
        ) do mlf, mlfrun, params
            # Since MLflow cannot search for runs that *do not* have a
            # certain tag, I tag all runs as "pending" for now. Later
            # "status" may be e.g. "usable" or "broken".
            settag(mlf, mlfrun, "status", "pending")

            # Let's log Git state.
            for repo in ["RSLModels.jl", "MGARegressors.jl"]
                repopath = "../$repo"
                git_commit = LibGit2.head(repopath)
                git_dirty = LibGit2.isdirty(GitRepo(repopath))
                git_message = LibGit2.message(
                    LibGit2.GitCommit(
                        LibGit2.GitRepo(repopath),
                        LibGit2.head(repopath),
                    ),
                )
                settag(mlf, mlfrun, "$repo.git_commit", git_commit)
                settag(mlf, mlfrun, "$repo.git_dirty", git_dirty)
                settag(mlf, mlfrun, "$repo.git_message", git_message)
            end

            # Configure.
            @info "Config:\n" * string(hps_vary_top)
            # @info "Info:\n" * string(info)
            # Got this from `rand(Int)`.
            rng = 9046600932655358988 + idx_rep
            logparam(mlf, mlfrun, "params.rng", rng)
            model = type_model(; rng, hps_fixed..., hps_vary_top...)

            # Fit.
            @info "Fitting model …"
            mach = machine(model, X, y)
            fit!(mach; verbosity=0)
            fitresult = fitted_params(mach)

            # Transform final model for analysis.
            #
            # Note that `x_min` and `x_max` may be extracted from the
            # fitresult for some but not all of the algorithms as of now
            # July 2025.
            #
            # Using the values from the DGP means that if `model` uses has
            # wiggle room (e.g. XCSF does) then the `rsmodel` ignores that.
            # This does not influence predictions, though.
            rsm = rsmodel(Float64, fitresult; xmin=dgp.x_min, xmax=dgp.x_max)
            nrules_default = count(getfield.(rsm.local_models, :isdefault))
            condset = rsm.conditions
            condset_nondef = onlynondefaultrules(condset)

            # Check whether predict of extracted `RSLModels.Model` is
            # close to predict of original machine. We're OK with
            # `approx` here because the `RSLModel` may use `Float32`
            # while the Python code uses `Float64`.
            y_rsm = output_mean(rsm, Tables.matrix(X)')
            y_mach = MLJ.predict(mach, X)
            # MGA yields distributional models, have to retrieve the
            # means first to be able to compare.
            if eltype(y_mach) <: Distribution
                y_mach = mean.(y_mach)
            end
            # Sanity checks improve my sanity!
            if !(y_rsm ≈ y_mach)
                @error "!(y_rsm ≈ y_mach)"
                logmetric(mlf, mlfrun, "yrsm_equal_ymach", 0.0)
            else
                logmetric(mlf, mlfrun, "yrsm_equal_ymach", 1.0)
            end

            # Number of rules including default rule(s).
            nrules_incldefault = length(condset)
            # Number of non-default rules.
            nrules_nondefault = length(condset) - nrules_default

            rprt = report(mach)
            convscore = convergencescore(fitresult, rprt)

            rate_overlap = if length(condset_nondef) <= 1
                0.0
            else
                overlap_rate(condset_nondef)
            end

            rate_coverage_X = coverage_rate_approx(condset_nondef, Matrix(X)')

            internals = [
                "internal.$(string(k))" => v for
                (k, v) in pairs(rprt) if v isa Real
            ]

            logmetricsbatch(
                mlf,
                mlfrun,
                "nrules_incldefault" => nrules_incldefault,
                "nrules_nondefault" => nrules_nondefault,
                "convscore" => convscore,
                "rate_overlap" => rate_overlap,
                "rate_coverage_X" => rate_coverage_X,
                internals...,
            )
            @info "Logged nrules_incldefault=$nrules_incldefault."
            @info "Logged nrules_nondefault=$nrules_nondefault."
            @info "Logged convscore=$convscore."
            @info "Logged rate_overlap=$rate_overlap."
            @info "Logged rate_coverage_X=$rate_coverage_X."
            @info "Logged internals: $internals."

            @info "Logging compressed optimization history …"
            hstry = history(fitresult, rprt, X, y, dgp; maxpoints=10)
            for metric in propertynames(hstry)
                mdict = getproperty(hstry, metric)
                # Works even if mdict is not a dict but a vector.
                idxs = sort(collect(keys(mdict)))
                ms = [
                    MLFlowRunDataMetric(
                        "alg.$metric", # key
                        mdict[k], # value
                        k, # step
                        0, # timestamp
                    ) for k in idxs
                ]
                # MLflow does not support logbatch for more than 1000, split it
                # in this case.
                for part in Iterators.partition(ms, 999)
                    if !isnothing(mlfrun)
                        logbatch(mlf, mlfrun.info.run_id, [], part, [])
                    end
                end
            end

            # Predict on training data.
            @info "Predicting on training data and logging distribution stats …"
            logAE(mlf, mlfrun, "train", mach, X, y, y_pred_dgp)

            # Predict on test data.
            datas_test = loadtestdata(dgpmeta)
            for (k, (; X_test, y_test, y_test_pred_dgp)) in datas_test
                @info "Predicting on test data $k and logging distribution " *
                      "stats …"
                logAE(
                    mlf,
                    mlfrun,
                    "test",
                    mach,
                    X_test,
                    y_test,
                    y_test_pred_dgp;
                    suffix=string(k),
                )
            end

            # Compute pairwise dissimilarity, want to store that as well.
            let dissim_pairwise = ScoresLiterate.dissim_cond_pairwise(
                    dgp.conditions,
                    condset,
                    Tables.matrix(X)',
                )
                min_model2dgp = minimum(dissim_pairwise; dims=1)
                min_dgp2model = minimum(dissim_pairwise; dims=2)
                @assert size(min_model2dgp) == (1, length(condset))
                @assert size(min_dgp2model) == (length(dgp.conditions), 1)

                sum_min_model2dgp = sum(min_model2dgp)
                sum_min_dgp2model = sum(min_dgp2model)
                logmetricsbatch(
                    mlf,
                    mlfrun,
                    "dissim.sum_min_model2dgp" => sum_min_model2dgp,
                    "dissim.sum_min_dgp2model" => sum_min_dgp2model,
                    "dissim" => (sum_min_model2dgp + sum_min_dgp2model) / 2,
                )
            end

            if gethostname() != "anaxagoras"
                mktempdir() do path
                    @info "Serializing fitresult …"
                    fpath = path * "/fitresult.jls"
                    serialize(fpath, fitresult)
                    @info "Logging fitresult artifact …"
                    logartifact(mlf, mlfrun, fpath)
                    @info "Serializing RSM …"
                    fpath = path * "/rsm.json"
                    serializemodel(fpath, rsm)
                    @info "Logging RSM artifact …"
                    logartifact(mlf, mlfrun, fpath)
                    return nothing
                end
            else
                @warn "Skipping storing model and condset on anaxagoras …"
            end

            # Now do some visualizations.
            if dimensions(dgp) == 2
                @info "Visualizing final model DGP comparison …"
                fig = Figure(; size=(600, 300))

                # Plot DGP.
                ax = Axis(fig[1, 1]; title="DGP")
                for cond in dgp.conditions
                    poly!(ax, cond; args_poly_condset...)
                end
                scatter!(ax, X.x1, X.x2; color=y)

                # Plot final model.
                ax = Axis(fig[1, 2]; title="Final $alg model")
                for cond in condset
                    poly!(ax, cond; args_poly_condset...)
                end
                scatter!(ax, X.x1, X.x2; color=y)

                # Plot unpruned model for DGPs.
                if alg == "DT"
                    ax = Axis(fig[1, 3]; title="Unpruned DT")
                    for cond in
                        rsmodel(
                        fitresult;
                        unpruned=true,
                        xmin=dgp.x_min,
                        xmax=dgp.x_max,
                    ).conditions
                        poly!(ax, cond; args_poly_condset...)
                    end
                    scatter!(ax, X.x1, X.x2; color=y)
                end

                if gethostname() == "anaxagoras"
                    display(current_figure())
                    println()
                    @warn "Skipping storing condset plot on anaxagoras …"
                else
                    mktempdir() do path
                        fpath = path * "/condset.pdf"
                        CairoMakie.save(fpath, fig)
                        logartifact(mlf, mlfrun, fpath)
                        return nothing
                    end
                end
            end

            return nothing
        end # runmlf
    end # for idx_rep in 1:nreps

    return nothing
end

function logdist(mlf, mlfrun, label, y; prefix="", suffix="")
    if !isempty(prefix) && prefix[end] != '.'
        prefix = "$prefix."
    end
    if !isempty(suffix) && suffix[1] != '.'
        suffix = ".$suffix"
    end
    logmetric(mlf, mlfrun, "$(prefix)$(label).mean$suffix", mean(y))
    logmetric(mlf, mlfrun, "$(prefix)$(label).std$suffix", std(y))
    statistics = [
        MLFlowRunDataMetric(
            "$(prefix)$(label).perc.$p$suffix",
            percentile(y, p),
            0,
            0,
        ) for p in [1, 10, 25, 50, 75, 90, 99]
    ]
    logbatch(mlf, mlfrun.info.run_id, [], statistics, [])
    return nothing
end

function logAE(mlf, mlfrun, prefix, mach, X, y, y_pred_dgp; suffix="")
    y_pred = MLJ.predict(mach, X)
    # MGA yields distributional models, have to retrieve the
    # mode first to be able to compare.
    if eltype(y_pred) <: Distribution
        # Note that if the output distributions weren't
        # unimodal and symmetrical, we'd better predict
        # using mean instead of mode to measure `rmse` (but
        # keep using mode for `mae`).
        y_pred = mode.(y_pred)
    end
    logdist(mlf, mlfrun, "abserr.y", abs.(y - y_pred); prefix, suffix)
    # Log AE to Bayes optimal predictions.
    return logdist(
        mlf,
        mlfrun,
        "abserr.y_pred_dgp",
        abs.(y_pred_dgp - y_pred);
        prefix,
        suffix,
    )
end

onlynondefaultrules(conds) = filter(c -> !c.isdefault, conds)

hasdefaultrules(conds) = any(c -> c.isdefault, conds)

function logmetricsbatch(mlf, mlfrun, kwpairs...)
    metrics =
        [MLFlowRunDataMetric(key, value, 0, 0) for (key, value) in kwpairs]
    return logbatch(mlf, mlfrun.info.run_id, [], metrics, [])
end
