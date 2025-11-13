using Accessors
using Arrow
using Dates
using Distributions
using LandscapeSimple
using LibGit2
using MGARegressors
using MLFlowUtils
using MLJ
using Profile
using PProf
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
using RSLModels.ScoresLiterate
using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.RuleSupport
using RunRSLBench.Utils

include("configdtregressor.jl")
include("configmga.jl")
include("configsuprb.jl")
include("configxcsf.jl")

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
Define a fixed order of HPO DGPs.
"""
function hpo_dgps()
    (; dgps, git_dgps) = getdgps()

    dgps = sort(dgps, [order(:rate_coverage_min; rev=true), :DX, :K])

    dgps[!, :ndatasets] .= 1
    dgps[!, :nreps] .= 3

    return (; dgps, git_dgps)
end

function hpo_dgp(idx_dgp)
    (; dgps, git_dgps) = hpo_dgps()
    row = dgps[idx_dgp, :]
    return loaddgp(row, git_dgps)
end

const m_hpo = convert(Int, log2(64))

# Seed for the scrambled Sobol' sequence–based config set. Got this from
# rand(Int). Keep this synchronized with _runprestudy.jl if you want to avoid
# rerunning!
const seedconfigs = 4309683285142664733

function _runhpo(
    idx_dgp::Int,
    alg::String,
    variant::String="";
    name_run::String="",
    testonly::Bool=false,
    shuffledgps::Bool=false,
    profile::Bool=false,
    nomlflow::Bool=false,
    fulllogs::Bool=false,
)
    (dgp, dgpmeta) = hpo_dgp(idx_dgp)
    type_model = modeltype(alg)

    DX = dimensions(dgp)

    # Some algorithms require `N` to set hyperparameters (e.g. it makes sense to
    # choose DTs' `min_samples_split` based on `N`). Using the hardcoded `N`
    # isn't nice but it's more important to me right now to load the actual
    # datasets (which could be queried for `N` obviously) at a lower level (in
    # `runreps`) and not here for parallelism's sake.
    N = Models.Ns_precomputed[DX]
    hps_fixed = hpsfixed(type_model, variant, N, DX; testonly=testonly)
    (; info, hps_vary) = hpsvary(type_model, variant, hps_fixed, DX, N)

    # Generate `2^m` configurations deterministically.
    m = m_hpo
    configs = configurations(Random.Xoshiro(seedconfigs), hps_vary; m=m)

    name_exp = "HPO"
    @info "" name_exp
    for (idxconfig, config) in enumerate(configs)
        runreps(
            dgp,
            dgpmeta,
            type_model,
            hps_fixed,
            config,
            dgpmeta.ndatasets,
            dgpmeta.nreps;
            alg,
            variant,
            name_exp,
            name_run,
            idxconfig,
            info,
            # ndatasets and nreps belong to study but they are also in dgpmeta
            # (`prestudy_dgps()` writes it to that DataFrame). I think this
            # doesn't matter enough to care right now.
            study=(; m, seedconfigs, dgpmeta.ndatasets, dgpmeta.nreps),
            fulllogs,
            loghistory=false,
            profile,
            nomlflow,
        )
    end

    return nothing
end

struct NullMLF end
MLFlowUtils.logmetric(::NullMLF, args...) = nothing
MLFlowUtils.logartifact(::NullMLF, args...) = nothing
MLFlowUtils.logbatch(::NullMLF, args...) = nothing
MLFlowUtils.settag(::NullMLF, args...) = nothing
MLFlowUtils.runmlf(f, mlf::NullMLF, args...; kwargs...) =
    f(mlf, nothing, nothing)

# runmlf must also be overridden
# and then add an option to runreps without mlflow
# and then run on the server & look at speed up

"""
Fit `nreps` times on `ndatasets` training datasets and eval on the other
available ones.
"""
function runreps(
    dgp,
    dgpmeta,
    # TODO Rename
    type_model,
    configfixed,
    config,
    # Number of training datasets to run on. Note that there are only up to 3
    # available (b/c pregenerated) as of 2025-04-29.
    ndatasets,
    nreps;
    alg=string(type_model),
    variant="",
    mlf=getmlf(; url=if gethostname() == "anaxagoras"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end),
    name_exp="unnamed",
    name_run="",
    idxconfig=nothing,
    info=(;),
    study=(;),
    fulllogs=false,
    loghistory=true,
    profile=false,
    nomlflow=false,
)
    set_mytheme!()

    if nomlflow
        mlf = NullMLF()
    end

    datas = loadtrainingdata(dgpmeta)
    seeddata_start = startseed(datas)
    ntrain = length(datas)

    N = nrow(first(datas)[2].X)
    @info "N=$N" nreps ndatasets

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

    dfalreadyrun_prestudy = Utils.searchrunsdf(
        mlf,
        getexperiment(mlf, "prestudy");
        filter="tags.status = \"usable\" " *
               "AND params.dgp.seeddgp = \"$(dgpmeta.seeddgp)\" " *
               "AND params.dgp.sha_condset = \"$(dgpmeta.sha_condset)\" " *
               "AND params.algorithm = \"$alg\" " *
               "AND params.variant = \"$variant\" ",
    )

    # Validate.
    allsettings = Dict(
        p => getproperty(type_model(), p) for p in propertynames(type_model())
    )
    configuredsettings = Dict(pairs(merge(configfixed, config)))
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

    profileif(profile) do profile
        for (seedtrain, (; X, y)) in collect(sort(datas))[1:ndatasets]
            for idx_rep in 1:nreps

                # Skip if this exact config/seedtrain/idx_rep combo was already
                # run for this algorithm/variant/DGP combo.
                #
                # If there are no runs then there are no columns and the
                # @rsubset fails.
                if !isempty(dfalreadyrun)
                    existing = @rsubset dfalreadyrun $"params.idxconfig" ==
                                          idxconfig &&
                                          $"params.run.seedtrain" ==
                                          seedtrain &&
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
                if !isempty(dfalreadyrun_prestudy)
                    existing =
                        @rsubset dfalreadyrun_prestudy $"params.idxconfig" ==
                                                       idxconfig &&
                                                       $"params.run.seedtrain" ==
                                                       seedtrain &&
                                                       $"params.run.idx_rep" ==
                                                       idx_rep
                    if nrow(existing) == 1
                        @info "Skipping configuration already marked " *
                              "usable in prestudy."
                        continue
                    elseif nrow(existing) > 1
                        @error "Configuration was marked usable already more " *
                               "than once in prestudy, should investigate!"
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
                    # Log study parameters.
                    prefixnt(
                        merge(study, (; seeddata_start, ntrain, N)),
                        "study.",
                    )...,
                    prefixnt((; seedtrain, idx_rep), "run.")...,
                    # Now all the fixed and tunable parameters.
                    algorithm=alg,
                    variant,
                    prefixnt(configfixed, "alg.fixed.")...,
                    prefixnt(unconfiguredsettings, "alg.fixed.")...,
                    prefixnt(config, "alg.")...,
                    prefixnt(info, "info.")...,
                    # Simplify grouping the results by config.
                    idxconfig,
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
                    @info "Config:\n" * string(config)
                    @info "Info:\n" * string(info)
                    rng = 100 + idx_rep
                    logparam(mlf, mlfrun, "params.rng", rng)
                    model = type_model(; rng, configfixed..., config...)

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
                    rsm = rsmodel(
                        Float64,
                        fitresult;
                        xmin=dgp.x_min,
                        xmax=dgp.x_max,
                    )
                    nrules_default =
                        count(getfield.(rsm.local_models, :isdefault))
                    condset = rsm.conditions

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
                    logmetric(
                        mlf,
                        mlfrun,
                        "nrules_incldefault",
                        nrules_incldefault,
                    )
                    logmetric(
                        mlf,
                        mlfrun,
                        "nrules_nondefault",
                        nrules_nondefault,
                    )
                    @info "Logged nrules_incldefault=$nrules_incldefault."
                    @info "Logged nrules_nondefault=$nrules_nondefault."

                    rprt = report(mach)
                    convscore = convergencescore(fitresult, rprt)
                    logmetric(mlf, mlfrun, "convscore", convscore)
                    @info "Logged convscore=$convscore."

                    for name in propertynames(rprt)
                        if getproperty(rprt, name) isa Real
                            logmetric(
                                mlf,
                                mlfrun,
                                "internal.$(string(name))",
                                getproperty(rprt, name),
                            )
                        end
                    end

                    if loghistory
                        @info "Logging optimization history …"
                        hstry = history(fitresult, rprt, X, y, dgp)
                        for metric in propertynames(hstry)
                            mdict = getproperty(hstry, metric)
                            idxs = sort(collect(keys(mdict)))
                            ms = [
                                MLFlowRunDataMetric(
                                    "alg.$metric", # key
                                    mdict[k], # value
                                    k, # step
                                    0, # timestamp
                                ) for k in idxs
                            ]
                            # MLflow does not support logbatch for more than
                            # 1000, split it in this case.
                            for part in Iterators.partition(ms, 999)
                                if !isnothing(mlfrun)
                                    logbatch(
                                        mlf,
                                        mlfrun.info.run_id,
                                        [],
                                        part,
                                        [],
                                    )
                                end
                            end
                        end
                    end

                    df_train_pred = DataFrame()
                    for seed in keys(datas)
                        X, y, y_pred_dgp = datas[seed]
                        let (X, y) = datas[seed]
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
                            colname = Symbol("seed_$seed")
                            df_train_pred[!, colname] = y_pred

                            # Clearly mark eval on training data to not accidentally
                            # poison metrics by forgetting that during eval.
                            prefix = seed == seedtrain ? "train." : ""

                            # Log absolute error statistics.
                            absolute_error = abs.(y - y_pred)
                            logmetric(
                                mlf,
                                mlfrun,
                                prefix * "absolute_error.mean.$seed",
                                mean(absolute_error),
                            )
                            if !fulllogs
                                @warn "Skipping additional error distribution stat logging!"
                            else
                                statistics = Dict(
                                    (prefix * "absolute_error.perc.1.$seed") => percentile(absolute_error, 1),
                                    (
                                        prefix *
                                        "absolute_error.perc.10.$seed"
                                    ) => percentile(absolute_error, 10),
                                    (
                                        prefix *
                                        "absolute_error.perc.25.$seed"
                                    ) => percentile(absolute_error, 25),
                                    (
                                        prefix *
                                        "absolute_error.perc.50.$seed"
                                    ) => percentile(absolute_error, 50),
                                    (
                                        prefix *
                                        "absolute_error.perc.75.$seed"
                                    ) => percentile(absolute_error, 75),
                                    (
                                        prefix *
                                        "absolute_error.perc.90.$seed"
                                    ) => percentile(absolute_error, 90),
                                    (
                                        prefix *
                                        "absolute_error.perc.99.$seed"
                                    ) => percentile(absolute_error, 99),
                                )
                                for (key, val) in pairs(statistics)
                                    logmetric(mlf, mlfrun, string(key), val)
                                end
                            end
                        end
                    end

                    # Skip this to save a little bit of time e.g. when just
                    # HPO'ing.
                    if !fulllogs
                        @warn "Skipping expensive dissim computation and " *
                              "full MAE logging"
                    else
                        # Compute pairwise dissimilarity, want to store that as well.
                        dissim_pairwise = ScoresLiterate.dissim_cond_pairwise(
                            dgp.conditions,
                            condset,
                            Tables.matrix(X)',
                        )

                        # Store pairwise dissim and AEs.
                        if gethostname() != "anaxagoras"
                            mktempdir() do path
                                fpath = path * "/df_train_pred.arrow"
                                Arrow.write(fpath, df_train_pred)
                                logartifact(mlf, mlfrun, fpath)
                                fpath = path * "/dissim_pairwise.arrow"
                                Arrow.write(
                                    fpath,
                                    DataFrame(
                                        dissim_pairwise,
                                        "rule" .*
                                        string.(1:size(dissim_pairwise, 2)),
                                    ),
                                )
                                logartifact(mlf, mlfrun, fpath)
                                return nothing
                            end
                        else
                            @warn "Skipping storing predictions and pairwise dissim on anaxagoras …"
                        end

                        # Log total dissimilarity.
                        logmetric(
                            mlf,
                            mlfrun,
                            "dissimilarity",
                            ScoresLiterate.dissim(dissim_pairwise),
                        )

                        if gethostname() != "anaxagoras"
                            mktempdir() do path
                                fpath = path * "/fitresult.jls"
                                @warn "Reconsider to not serialize (this is not future proof!)"
                                serialize(fpath, fitresult)
                                logartifact(mlf, mlfrun, fpath)
                                fpath = path * "/rsm.jls"
                                @warn "Reconsider to not serialize (this is not future proof!)"
                                serialize(fpath, rsm)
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
                    end

                    if false
                        @warn "Skipping XCSF analysis …"

                        error(
                            "Have to add the new rules interface (see commits from ~2024-12-19)",
                        )

                        # TODO Compute intermediate distances to DGP (XCSF via callback, DT via tree, SupRB?)

                        # Log XCSF internal performance measurements.
                        if alg == "XCSF"
                            @warn "Move this to new interface"
                            train =
                                fitted_params(mach).model.pymodel.get_metrics()["train"]
                            broadcast(
                                (metric, step) -> logmetric(
                                    mlf,
                                    mlfrun,
                                    "alg.train",
                                    metric;
                                    step=step,
                                ),
                                train,
                                1:length(train),
                            )
                        end
                    end

                    return nothing
                end # runmlf

                # Ugly af but if I profile, I want to only run a single rep.
                if profile
                    break
                end
            end # for idx_rep in 1:nreps

            # Ugly af but if I profile, I want to only run a single dataset.
            if profile
                break
            end
        end # for (seedtrain, (; X, y)) in collect(sort(datas))[1:ndatasets]
    end # profileif

    return nothing
end

function profileif(f, pred)
    if pred
        Profile.clear()
        timestamp = Dates.format(Dates.now(), dateformat"yyyy-mm-dd HH-MM-SS")
        @warn "Doing a profile now ($timestamp), as requested! " *
              "Disable this for production!"
        @profile f(pred)
        fname = "$timestamp profile.pb.gz"
        pprof(; web=false, out=fname)
        @info "Done writing profile."
    else
        f(pred)
    end
end
