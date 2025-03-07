using Accessors
using Distributions
using LandscapeSimple
using MGARegressors
using MLFlowUtils
using MLJ
using Random
using Serialization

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

function getdgps(; shuffle=false)
    # 648728 was run on 2025-01-09.
    jobid = "648728"
    # A selection was made at this Git commit on 2025-01-20.
    git = "0d7e7ae4d09e742f23b34394b678b57761fb2576-dirty"
    seedcs = 1
    seeddgp = 2
    dgps, git_dgps =
        Experiments.dgps(jobid; seedcs=seedcs, seed=seeddgp, git=git)
    if shuffle
        dgps = dgps[shuffle(1:nrow(dgps)), :]
    else
        sort!(dgps, [:DX, :rate_coverage_min, :K, :rate_overlap])
    end
    return (; dgps, git_dgps)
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

    # Load the DGP.
    (; dgps, git_dgps) = getdgps(; shuffle=shuffledgps)
    row_dgp = dgps[idx_dgp, :]
    dgp = row_dgp.dgp

    # Brace yourself for some ugly code.
    dgpmeta = Dict(pairs(row_dgp))
    delete!(dgpmeta, :dgp)
    dgpmeta[:sha_condset] = dgpmeta[:sha]
    delete!(dgpmeta, :sha)
    dgpmeta[:git] = git_dgps
    dgpmeta = NamedTuple(dgpmeta)

    @info "Using DGPs from selection at Git commit $git_dgps."
    @info "DGP with index $idx_dgp corresponds to condset with SHA $(dgpmeta.sha_condset)."

    Nfactor = 32
    N = 2^dimensions(dgp) * Nfactor
    ntrain = 3
    ntest = 3
    nreps = 3
    # For each config, gen 3 training and 3 test sets (sizes N and 2N).
    seeddata_start = 100
    seeddatas = seeddata_start:(seeddata_start + ntrain - 1)
    # Make sure used seeds do not overlap.
    seeddata_test_start = seeddatas[end] + 1000
    seeddatas_test = seeddata_test_start:(seeddata_test_start + ntest - 1)
    @info "ntrain=$ntrain, ntest=$ntest, nreps=$nreps"
    datas_unstdz =
        [(s, draw_data(Random.Xoshiro(s), dgp, N)) for s in seeddatas]
    datas_unstdz_test =
        [(s, draw_data(Random.Xoshiro(s), dgp, N)) for s in seeddatas_test]

    # We standardize everything with the pooled training data.
    y_pooled_unstdz = reduce(vcat, [y for (_, (_, y, _)) in datas_unstdz])
    mach_stdz = machine(Standardizer(), y_pooled_unstdz)
    MLJ.fit!(mach_stdz; verbosity=0)

    datas = []
    for (s, (X, y, M)) in datas_unstdz
        local y_stdz = MLJ.transform(mach_stdz, y)
        push!(datas, (s, (X, y_stdz, M)))
    end
    datas_test = []
    for (s, (X, y, M)) in datas_unstdz_test
        local y_stdz = MLJ.transform(mach_stdz, y)
        push!(datas_test, (s, (X, y_stdz, M)))
    end

    # Compute DGP's own performance on the test data.
    maes_dgp = Dict()
    rmses_dgp = Dict()
    for (seedtest, (X_test, y_test, _)) in datas_test
        y_test_pred_dgp = output_mean(dgp, X_test)
        # Have to apply the standardization transformation to unstandardized DGP
        # outputs.
        y_test_pred_dgp_stdz = MLJ.transform(mach_stdz, y_test_pred_dgp)
        maes_dgp[seedtest] = mae(y_test_pred_dgp_stdz, y_test)
        rmses_dgp[seedtest] = rmse(y_test_pred_dgp_stdz, y_test)
    end

    type_model = if alg == "XCSF"
        XCSF
    elseif alg == "SupRB"
        SupRB
    elseif alg == "DT"
        DTRegressor
    elseif alg == "MGA"
        MGARegressor
    end
    hps_fixed = hpsfixed(type_model, variant, N; testonly=testonly)
    (; info, hps_vary) = hpsvary(type_model, variant, hps_fixed, N)

    # Generate `2^m` configurations deterministically.
    m = 5
    seedconfigs = 31
    configs = configurations(Random.Xoshiro(seedconfigs), hps_vary; m=m)

    urlmlf = if gethostname() == "anaxagoras"
        "http://localhost:5001/api"
    else
        "http://localhost:5000/api"
    end
    mlf = getmlf(; url=urlmlf)
    name_exp = "rundton"
    @info "urlmlf=$urlmlf, name_exp=$name_exp"
    for (idxconfig, config) in enumerate(configs)
        # Fit `nreps` times on each training set.
        for (seedtrain, (X, y, _)) in datas
            X = MLJ.table(X')
            for idx_rep in 1:nreps
                runmlf(
                    mlf,
                    name_exp;
                    name_run=name_run,
                    check_gitdirty=false,
                    rerun=true,
                    # Log DGP metadata.
                    prefixnt(dgpmeta, "dgp.")...,
                    # Log study parameters.
                    prefixnt(
                        (;
                            m,
                            seedconfigs,
                            seeddata_start,
                            seeddata_test_start,
                            ntrain,
                            ntest,
                            nreps,
                            seedtrain,
                            idx_rep,
                            N,
                            Nfactor,
                        ),
                        "study.",
                    )...,
                    # Now all the fixed and tunable parameters.
                    algorithm=alg,
                    prefixnt(hps_fixed, "alg.")...,
                    prefixnt(config, "alg.")...,
                    prefixnt(info, "info.")...,
                    # Simplify grouping the results by config.
                    idxconfig=idxconfig,
                ) do mlf, mlfrun, params
                    # Configure.
                    @info "Config:\n" * string(config) * "\n" * string(info)
                    model = type_model(;
                        rng=100 + idx_rep,
                        hps_fixed...,
                        config...,
                    )

                    # Fit.
                    @info "Fitting model …"
                    if testonly
                        @warn "`testonly==true`, i.e. the model is likely not " *
                              "fitted properly"
                    end
                    mach = machine(model, X, y)
                    fit!(mach; verbosity=0)
                    fitresult = fitted_params(mach)

                    # Transform final model for analysis.
                    rsm = rsmodel(
                        Float32,
                        fitresult;
                        xmin=dgp.x_min,
                        xmax=dgp.x_max,
                    )
                    # idx_nondefault =
                    #     findall(lomo -> !lomo.isdefault, rsm.local_models)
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
                    logmetric(
                        mlf,
                        mlfrun,
                        "nrules_nondefault",
                        nrules_nondefault,
                    )
                    @info "Logged nrules_incldefault=$nrules_incldefault."
                    @info "Logged nrules_nondefault=$nrules_nondefault."

                    rprt = report(mach)
                    convscore = convergencescore(model, fitresult, rprt)
                    logmetric(mlf, mlfrun, "convscore", convscore)
                    @info "Logged convscore=$convscore."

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

                    if dimensions(dgp) == 2
                        @info "Visualizing final model DGP comparison …"
                        fig = Figure(; size=(600, 300))

                        # Plot DGP.
                        ax = Axis(fig[1, 1])
                        for cond in dgp.conditions
                            poly!(ax, cond; args_poly_condset...)
                        end

                        # Plot final model.
                        ax = Axis(fig[1, 2])
                        for cond in condset
                            poly!(ax, cond; args_poly_condset...)
                        end

                        # Plot unpruned model for DGPs.
                        if alg == "DT"
                            ax = Axis(fig[1, 3])
                            for cond in
                                rsmodel(
                                fitresult;
                                unpruned=true,
                                xmin=dgp.x_min,
                                xmax=dgp.x_max,
                            ).conditions
                                poly!(ax, cond; args_poly_condset...)
                            end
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

                    # Evaluate.
                    for (seedtest, (X_test, y_test, _)) in datas_test
                        # TODO Right now we do not explicitly store the
                        # `seedtest`.
                        X_test = MLJ.table(X_test')
                        y_test_pred = predict(mach, X_test)
                        # MGA yields distributional models, have to retrieve the
                        # means first to be able to compare.
                        if eltype(y_test_pred) <: Distribution
                            # Note that if the output distributions weren't
                            # unimodal and symmetrical, we'd better predict
                            # using mean instead of mode to measure `rmse` (but
                            # keep using mode for `mae`).
                            y_test_pred = mode.(y_test_pred)
                        end
                        logmetric(mlf, mlfrun, "mae", mae(y_test_pred, y_test))
                        logmetric(
                            mlf,
                            mlfrun,
                            "rmse",
                            rmse(y_test_pred, y_test),
                        )
                        # While there is no need to store this in each and every
                        # run, it makes later processing much more convenient.
                        logmetric(mlf, mlfrun, "dgp.mae", maes_dgp[seedtest])
                        logmetric(mlf, mlfrun, "dgp.rmse", rmses_dgp[seedtest])

                        diss = ScoresLiterate.dissim(
                            dgp.conditions,
                            condset,
                            Tables.matrix(X)',
                        )
                        logmetric(mlf, mlfrun, "dissimilarity", diss)
                    end
                end
            end
        end
    end

    return nothing
end
