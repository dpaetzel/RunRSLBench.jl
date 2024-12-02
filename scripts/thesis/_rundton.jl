using Accessors
using LandscapeSimple
using MLFlowUtils
using MLJ
using Random
using Serialization

using RSLModels.Models
using RunRSLBench.Experiments
using RunRSLBench.RuleSupport

DT = @load DecisionTreeRegressor pkg = DecisionTree

function prefixnt(nt, prefix)
    return NamedTuple(Symbol("$prefix$k") => v for (k, v) in pairs(nt))
end

function getdgps()
    # 642460 was run on 2024-11-13T17:19 and is the most recent gendgps.jl run
    # as of 2024-11-18.
    jobids = ["642460"]
    seedcs = 1
    seeddgp = 2
    # Load the most recent selection.
    git = nothing
    dgps, git_dgps =
        Experiments.dgps(jobids; seedcs=seedcs, seed=seeddgp, git=git)
    return (; dgps, git_dgps)
end

function doit(idx_dgp::Int=1; name_run::String="")
    # Load the DGP.
    (; dgps, git_dgps) = getdgps()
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

    N = 2^dimensions(dgp) * 100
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
    datas = [(s, draw_data(Random.Xoshiro(s), dgp, N)) for s in seeddatas]
    datas_test =
        [(s, draw_data(Random.Xoshiro(s), dgp, N)) for s in seeddatas_test]

    # Compute DGP's own performance on the test data.
    maes_dgp = Dict()
    rmses_dgp = Dict()
    for (seedtest, (X_test, y_test, _)) in datas_test
        y_test_pred_dgp = output_mean(dgp, X_test)
        maes_dgp[seedtest] = mae(y_test_pred_dgp, y_test)
        rmses_dgp[seedtest] = rmse(y_test_pred_dgp, y_test)
    end

    # Range of allowed number of rules.
    K_min = 1
    # DTs are typically grown and then pruned, thus give a little bit more
    # leeway wrt to rule count.
    #
    # Note that the scikit-learn docs say “the tree construction algorithm
    # attempts to generate balanced trees, they will not always be balanced.”
    # (and DecisionTree.jl seems to be a reimplementation of that?).
    K_max = 256
    max_depth_min = max(1, ceil(log2(K_min / 2)))
    max_depth_max = max(max_depth_min + 1, ceil(log2(K_max / 2)))

    hps_fixed = (;
        # DecisionTree.jl's pruning may not be sensible for regression trees.
        post_prune=false,
        # Always consider all features.
        # n_subfeatures::Int = 0::(_ ≥ -1)
        n_subfeatures=0,
    )

    hps_vary = (;
        # Would love to do mkscale_minmax but then it uses Floats and not Ints.
        max_depth=mkscale_discrete(max_depth_min:max_depth_max),
        # min_samples_leaf::Int = 5::(_ ≥ 0)
        min_samples_leaf=Int ∘ round ∘ mkscale_geo(2, round(Int, 0.05 * N)),
        # min_samples_split::Int = 2::(_ ≥ 2)
        min_samples_split=Int ∘ round ∘ mkscale_geo(2, round(Int, 0.05 * N)),
        # The minimum amount of impurity a node has to have to possibly split
        # it?
        # min_purity_increase::Float64 = 0.0::(_ ≥ 0)
        min_purity_increase=mkscale_geo(0.0f0, 2.0f0),
        # Used as 2nd argument to `prune_tree`. Merge leaves having combined
        # purity `>= merge_purity_threshold`.
        # merge_purity_threshold::Float64 = 1.0::(0 ≤ _ ≤ 1)
        merge_purity_threshold=mkscale_geo(0.0f0, 1.0f0),
        # feature_importance::Symbol = :impurity::(_ ∈ (:impurity, :split))
        # feature_importance => :impurity,
    )
    if hps_fixed.post_prune
        @warn "`post_prune` activated, have to consider a sensible value for merge_purity_threshold"
    end

    # Generate `2^m` configurations deterministically.
    m = 7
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
                        ),
                        "study.",
                    )...,
                    # Now all the fixed and tuned parameters.
                    hps_fixed...,
                    config...,
                    (; K_min, K_max)...,
                    # Simplify grouping the results by config.
                    idxconfig=idxconfig,
                ) do mlf, mlfrun, params
                    # Configure.
                    model = DT(; rng=100 + idx_rep, hps_fixed..., config...)

                    # Fit.
                    mach = machine(
                        TransformedTargetModel(
                            model;
                            # Be careful here, probabilistic models are not
                            # supported (sample space transforms differ from
                            # deterministic transforms).
                            transformer=Standardizer(),
                        ),
                        X,
                        y,
                    )
                    fit!(mach; verbosity=0)
                    condset = rules(DT, fitted_params(mach).model).intervals
                    logmetric(mlf, mlfrun, "nrules", length(condset))
                    if gethostname() != "anaxagoras"
                        mktempdir() do path
                            fpath = path * "/model.jls"
                            serialize(fpath, fitted_params(mach).model)
                            logartifact(mlf, mlfrun, fpath)
                            fpath = path * "/condset.jls"
                            serialize(fpath, condset)
                            logartifact(mlf, mlfrun, fpath)
                            return nothing
                        end
                    else
                        @warn "Skipping storing model and condset on anaxagoras …"
                    end

                    # Evaluate.
                    for (seedtest, (X_test, y_test, _)) in datas_test
                        # TODO Right now we do not explicitly store the
                        # `seedtest`.
                        X_test = MLJ.table(X_test')
                        y_test_pred = predict(mach, X_test)
                        logmetric(
                            mlf,
                            mlfrun,
                            "mae",
                            mae(y_test_pred, y_test);
                        )
                        logmetric(
                            mlf,
                            mlfrun,
                            "rmse",
                            rmse(y_test_pred, y_test);
                        )
                        # While there is no need to store this in each and every
                        # run, it makes later processing much more convenient.
                        logmetric(mlf, mlfrun, "dgp.mae", maes_dgp[seedtest])
                        logmetric(mlf, mlfrun, "dgp.rmse", rmses_dgp[seedtest])
                    end
                end
            end
        end
    end

    return nothing
end
