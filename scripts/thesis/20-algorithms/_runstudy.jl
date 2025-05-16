using Accessors
using Arrow
using Distributions
using LandscapeSimple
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

using RSLModels.Intervals
using RSLModels.Models
using RSLModels.ScoresLiterate
using RunRSLBench.Experiments
using RunRSLBench.Plots
using RunRSLBench.RuleSupport
using RunRSLBench.Utils

include("configdt.jl")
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

"""
The rate of overall progress that has been made within the last `rate *
length(scores)` measurements given by `scores`: The absolute difference between
the final and the `rate * length(scores)`th from last score divided by the
difference between the largest and smallest scores ever recorded (i.e. the total
progress).

# Arguments

- `scores::AbstractVector`: The measurements to use to compute the convergence
  score.
- `rate::Real=0.2`: Rate in [0, 1] of total measurements to consider (rounded up
  and at least 1). `0.2` means that the 20% last scores are used.
"""
function convergencescore(scores::AbstractVector; rate=0.2)
    # How many scores to consider, at least 1.
    niter = max(ceil(Int, rate * length(scores)), 1)

    totalprogress = maximum(scores) - minimum(scores)

    # If no progress was made at all, the score is maximal.
    if totalprogress == 0
        return typemax(eltype(scores))
    else
        # `abs` is used here in case the `scores` is not monotonous (e.g. the
        # case for XCSF).
        return abs(scores[end] - scores[end - niter]) / totalprogress
    end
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
# Arguments

- `testonly::Bool=false`: Set this to true to only fit expensive models (e.g.
  SupRB, XCSF) for a few iterations. Useful to check whether the code runs
  through or to `infiltrate` somewhere to add features.
"""
function doit(
    alg,
    variant="",
    idx_dgp::Int=1;
    name_run::String="",
    testonly::Bool=false,
    shuffledgps::Bool=false,
)
    set_mytheme!()

    dgp, dgpmeta = loaddgp(idx_dgp; shuffledgps)

    nreps = 3

    if testonly
        @warn "`testonly==true`, i.e. the model is likely not " *
              "fitted properly"
    end

    type_model = modeltype(alg)

    # Some algorithms require `N` to set hyperparameters (e.g. it makes sense to
    # choose DTs' `min_samples_split` based on `N`). Using the hardcoded `N`
    # isn't nice but it's more important to me right now to load the actual
    # datasets (which could be queried for `N` obviously) at a lower level (in
    # `runreps`) and not here for parallelism's sake.
    N = Models.Ns_precomputed[dimensions(dgp)]
    hps_fixed = hpsfixed(type_model, variant, N; testonly=testonly)
    (; info, hps_vary) = hpsvary(type_model, variant, hps_fixed, N)

    # Generate `2^m` configurations deterministically.
    m = 5
    seedconfigs = 31
    configs = configurations(Random.Xoshiro(seedconfigs), hps_vary; m=m)

    name_exp = "rundton"
    @info "" name_exp
    for (idxconfig, config) in enumerate(configs)
        # Fit `nreps` times on each training set.
        runreps(
            dgp,
            dgpmeta,
            type_model,
            merge(config, hps_fixed),
            nreps;
            alg,
            study=(; m, seedconfigs, nreps),
        )
    end
end

function prestudy_dgps()
    (; dgps, git_dgps) = getdgps()

    # The main configs to use for the prestudy.
    DX_K_rcm = DataFrame([
        (; DX=5, K=1, rate_coverage_min=0.8f0),
        (; DX=5, K=20, rate_coverage_min=0.8f0),
        (; DX=9, K=9, rate_coverage_min=0.8f0),
        (; DX=9, K=20, rate_coverage_min=0.8f0),
    ])
    dgps_sel = rightjoin(dgps, DX_K_rcm; on=names(DX_K_rcm))

    # Add columns for nreps and ndatasets and plan to eval 2 per group on 3×3
    # instead of 1×1.
    seed = 39
    rng = Random.Xoshiro(seed)
    combine(@groupby dgps_sel :DX :K) do sdf
        ndatasets = ones(Int, nrow(sdf))
        nreps = ones(Int, nrow(sdf))
        idx_ext = sample(rng, eachindex(nreps), 2)
        ndatasets[idx_ext] .= 3
        nreps[idx_ext] .= 3
        sdf[!, :ndatasets] = ndatasets
        sdf[!, :nreps] = nreps
        return sdf
    end

    # Add single-config sentinel for each with rcm=0.5 (test carry-over to other
    # rcm).
    DX_K_rcm[:, :rate_coverage_min] .= 0.5f0
    dgps05 = rightjoin(dgps, DX_K_rcm; on=names(DX_K_rcm))
    # Make this deterministic.
    seed = 40
    rng = Random.Xoshiro(seed)
    dgps_sentinels = combine(@groupby dgps05 :DX :K) do sdf
        # Eval sentinels always on 3×3 as well.
        #
        # Since adding an entry to a row isn't possible, we add this to the
        # SubDataFrame. Doesn't matter because we then sample a single row
        # anyways.
        sdf[!, :ndatasets] .= 3
        sdf[!, :nreps] .= 3
        return sample(rng, eachrow(sdf))
    end
    append!(dgps_sel, dgps_sentinels)

    # Make sentinels run close to their companions.
    sort!(dgps_sel, [:DX, :K])
    return (; dgps_sel, git_dgps)
end

function prestudy_dgp(idx_dgp)
    dgps_sel, git_dgps = prestudy_dgps()
    row = dgps_sel[idx_dgp, :]
    return merge(loaddgp(row, git_dgps), (; row.ndatasets, row.nreps))
end

const m_prestudy = convert(Int, log2(16))

function runprestudy(
    idx_dgp::Int,
    alg::String,
    variant::String="";
    name_run::String="",
    testonly::Bool=false,
    shuffledgps::Bool=false,
)
    (dgp, dgpmeta, nreps, ndatasets) = prestudy_dgp(idx_dgp)
    type_model = modeltype(alg)

    # Some algorithms require `N` to set hyperparameters (e.g. it makes sense to
    # choose DTs' `min_samples_split` based on `N`). Using the hardcoded `N`
    # isn't nice but it's more important to me right now to load the actual
    # datasets (which could be queried for `N` obviously) at a lower level (in
    # `runreps`) and not here for parallelism's sake.
    N = Models.Ns_precomputed[dimensions(dgp)]
    hps_fixed = hpsfixed(type_model, variant, N; testonly=testonly)
    (; info, hps_vary) = hpsvary(type_model, variant, hps_fixed, N)

    # Generate `2^m` configurations deterministically.
    m = m_prestudy
    seedconfigs = 4
    configs = configurations(Random.Xoshiro(seedconfigs), hps_vary; m=m)

    name_exp = "prestudy"
    @info "" name_exp
    for (idxconfig, config) in enumerate(configs)
        runreps(
            dgp,
            dgpmeta,
            type_model,
            merge(config, hps_fixed),
            ndatasets,
            nreps;
            alg,
            name_exp,
            name_run,
            idxconfig,
            info,
            study=(; m, seedconfigs, nreps),
            loghistory=false,
        )
    end

    return nothing
end

"""
Fit `nreps` times on `ndatasets` training datasets, eval on all available test
sets.
"""
function runreps(
    dgp,
    dgpmeta,
    # TODO Rename
    type_model,
    config,
    # Number of training datasets to run on. Note that there are only up to 3
    # available (b/c pregenerated) as of 2025-04-29.
    ndatasets,
    nreps;
    alg=string(type_model),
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
    loghistory=true,
)
    datas = loadtrainingdata(dgp, dgpmeta)
    datas_test = loadtestdata(dgp, dgpmeta)
    seeddata_start = startseed(datas)
    seeddata_test_start = startseed(datas_test)
    ntrain = length(datas)
    ntest = length(datas_test)

    N = nrow(first(datas)[2].X)
    @info "N=$N" nreps ndatasets

    for (seedtrain, (; X, y)) in collect(sort(datas))[1:ndatasets]
        for idx_rep in 1:nreps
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
                    merge(
                        study,
                        (;
                            seeddata_start,
                            seeddata_test_start,
                            ntrain,
                            ntest,
                            N,
                        ),
                    ),
                    "study.",
                )...,
                prefixnt((; seedtrain, idx_rep), "run.")...,
                # Now all the fixed and tunable parameters.
                algorithm=alg,
                prefixnt(config, "alg.")...,
                prefixnt(info, "info.")...,
                # Simplify grouping the results by config.
                idxconfig,
            ) do mlf, mlfrun, params
                # Configure.
                @info "Config:\n" * string(config) * "\n" * string(info)
                model = type_model(; rng=100 + idx_rep, config...)

                # Fit.
                @info "Fitting model …"
                mach = machine(model, X, y)
                fit!(mach; verbosity=0)
                fitresult = fitted_params(mach)

                # Transform final model for analysis.
                rsm =
                    rsmodel(Float32, fitresult; xmin=dgp.x_min, xmax=dgp.x_max)
                # idx_nondefault =
                #     findall(lomo -> !lomo.isdefault, rsm.local_models)
                nrules_default = count(getfield.(rsm.local_models, :isdefault))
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
                if !(y_rsm ≈ y_mach)
                    @error "!(y_rsm ≈ y_mach)"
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
                logmetric(mlf, mlfrun, "nrules_nondefault", nrules_nondefault)
                @info "Logged nrules_incldefault=$nrules_incldefault."
                @info "Logged nrules_nondefault=$nrules_nondefault."

                rprt = report(mach)
                convscore = convergencescore(model, fitresult, rprt)
                logmetric(mlf, mlfrun, "convscore", convscore)
                @info "Logged convscore=$convscore."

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
                            logbatch(mlf, mlfrun.info.run_id, [], part, [])
                        end
                    end
                end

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

                if gethostname() != "anaxagoras"
                    mktempdir() do path
                        fpath = path * "/fitresult.jls"
                        serialize(fpath, fitresult)
                        logartifact(mlf, mlfrun, fpath)
                        fpath = path * "/rsm.jls"
                        serialize(fpath, rsm)
                        logartifact(mlf, mlfrun, fpath)
                        return nothing
                    end
                else
                    @warn "Skipping storing model and condset on anaxagoras …"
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

                # Predict on test data.
                df_test_pred = DataFrame()
                for (seedtest, (; X_test, y_test, y_test_pred_dgp)) in
                    datas_test
                    y_test_pred = MLJ.predict(mach, X_test)
                    # MGA yields distributional models, have to retrieve the
                    # means first to be able to compare.
                    if eltype(y_test_pred) <: Distribution
                        # Note that if the output distributions weren't
                        # unimodal and symmetrical, we'd better predict
                        # using mean instead of mode to measure `rmse` (but
                        # keep using mode for `mae`).
                        y_test_pred = mode.(y_test_pred)
                    end
                    colname = Symbol("seedtest_$seedtest")
                    df_test_pred[!, colname] = y_test_pred
                end

                # Compute pairwise dissimilarity, want to store that as well.
                dissim_pairwise = ScoresLiterate.dissim_cond_pairwise(
                    dgp.conditions,
                    condset,
                    Tables.matrix(X)',
                )

                # Log total dissimilarity.
                logmetric(
                    mlf,
                    mlfrun,
                    "dissimilarity",
                    ScoresLiterate.dissim(dissim_pairwise),
                )

                # Store pairwise dissim and AEs.
                if gethostname() != "anaxagoras"
                    mktempdir() do path
                        fpath = path * "/df_test_pred.arrow"
                        Arrow.write(fpath, df_test_pred)
                        logartifact(mlf, mlfrun, fpath)
                        fpath = path * "/dissim_pairwise.arrow"
                        Arrow.write(
                            fpath,
                            DataFrame(
                                dissim_pairwise,
                                "rule" .* string.(1:size(dissim_pairwise, 2)),
                            ),
                        )
                        logartifact(mlf, mlfrun, fpath)
                        return nothing
                    end
                else
                    @warn "Skipping storing predictions and pairwise dissim on anaxagoras …"
                end

                return nothing
            end
        end
    end

    return nothing
end
